#include "mosaic/scene/prefab.hpp"

#include <algorithm>
#include <unordered_set>
#include <utility>

#include <mosaic/core/json_reflect.hpp>

#include <mosaic_internal/json_access.hpp>

#include "document_links.hpp"

namespace mosaic::scene {

using mosaic::detail::JsonAccess;

namespace {

[[nodiscard]] u64 EntityKey(mosaic::ecs::Entity e) noexcept {
  return (static_cast<u64>(e.index) << 32u) | static_cast<u64>(e.version);
}

void RollbackEntities(mosaic::ecs::World &world, const std::vector<mosaic::ecs::Entity> &spawned) {
  for (auto it = spawned.rbegin(); it != spawned.rend(); ++it) {
    if (world.IsValid(*it)) {
      mosaic::world::DestroyEntity(world, *it);
    }
  }
}

/* Extracts the authored relative name of an entity entry from either top-level
   `"name"` or its `"name"` component payload. */
[[nodiscard]] std::string ExtractRelativeEntityName(const nlohmann::json &ent_json) {
  if (ent_json.contains("name") && ent_json.at("name").is_string()) {
    return ent_json.at("name").get<std::string>();
  }
  if (ent_json.contains("components") && ent_json.at("components").is_object()) {
    const auto &comps = ent_json.at("components");
    const auto nit = comps.find("name");
    if (nit != comps.end()) {
      const auto &entry = *nit;
      if (entry.is_string()) {
        return entry.get<std::string>();
      }
      if (entry.is_object()) {
        if (entry.contains("data")) {
          const auto &d = entry.at("data");
          if (d.is_string()) {
            return d.get<std::string>();
          }
          if (d.is_object() && d.contains("name") && d.at("name").is_string()) {
            return d.at("name").get<std::string>();
          }
        } else if (entry.contains("name") && entry.at("name").is_string()) {
          return entry.at("name").get<std::string>();
        }
      }
    }
  }
  return {};
}

[[nodiscard]] Result<u32> ParseOverrideSchemaVersion(const nlohmann::json &v,
                                                     std::string_view component_name) {
  if (v.is_number_unsigned()) {
    const u64 raw = v.get<u64>();
    if (raw > static_cast<u64>(U32_MAX)) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure,
                "Component '" + std::string(component_name) + "' version exceeds u32 range"});
    }
    return static_cast<u32>(raw);
  }
  if (v.is_number_integer()) {
    const i64 raw = v.get<i64>();
    if (raw < 0 || raw > static_cast<i64>(U32_MAX)) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure, "Component '" + std::string(component_name) +
                                                 "' version must be a non-negative u32"});
    }
    return static_cast<u32>(raw);
  }
  return std::unexpected(
      Error{ErrorCategory::ParseFailure,
            "Component '" + std::string(component_name) + "' version must be an integer"});
}

/* Parses per-node `"overrides"` on a nested prefab entry. Supports either an
   array of `{target_entity_name, component_name, patch}` objects or a compact
   object mapping `{component_name: patch_object}` for the nested root. */
[[nodiscard]] Result<std::vector<PrefabOverride>> ParseNodeOverrides(const nlohmann::json &ent_json,
                                                                     std::size_t entity_index,
                                                                     const TypeRegistry &registry) {
  std::vector<PrefabOverride> out;

  if (ent_json.contains("overrides")) {
    const auto &ov_json = ent_json.at("overrides");
    if (ov_json.is_array()) {
      out.reserve(ov_json.size());
      for (std::size_t i = 0u; i < ov_json.size(); ++i) {
        const auto &item = ov_json[i];
        if (!item.is_object()) {
          return std::unexpected(
              Error{ErrorCategory::ParseFailure, "Nested prefab override " + std::to_string(i) +
                                                     " on entity " + std::to_string(entity_index) +
                                                     " must be a JSON object"});
        }
        std::string target_name;
        if (item.contains("target_entity_name")) {
          if (!item.at("target_entity_name").is_string()) {
            return std::unexpected(Error{ErrorCategory::ParseFailure,
                                         "Nested prefab override 'target_entity_name' on entity " +
                                             std::to_string(entity_index) + " must be a string"});
          }
          target_name = item.at("target_entity_name").get<std::string>();
        }
        if (!item.contains("component_name") || !item.at("component_name").is_string() ||
            item.at("component_name").get<std::string>().empty()) {
          return std::unexpected(Error{ErrorCategory::ParseFailure,
                                       "Nested prefab override on entity " +
                                           std::to_string(entity_index) +
                                           " requires a non-empty string 'component_name'"});
        }
        if (!item.contains("patch") || !item.at("patch").is_object()) {
          return std::unexpected(
              Error{ErrorCategory::ParseFailure, "Nested prefab override on entity " +
                                                     std::to_string(entity_index) +
                                                     " requires a JSON object 'patch'"});
        }
        out.push_back(PrefabOverride{
            .target_entity_name = std::move(target_name),
            .component_name = item.at("component_name").get<std::string>(),
            .patch = JsonAccess::Adopt(nlohmann::json(item.at("patch"))),
        });
      }
    } else if (ov_json.is_object()) {
      for (const auto &[comp_name, patch_val] : ov_json.items()) {
        if (comp_name.empty() || !patch_val.is_object()) {
          return std::unexpected(Error{ErrorCategory::ParseFailure,
                                       "Nested prefab override map on entity " +
                                           std::to_string(entity_index) +
                                           " must map non-empty component names to JSON objects"});
        }
        out.push_back(PrefabOverride{
            .target_entity_name = {},
            .component_name = comp_name,
            .patch = JsonAccess::Adopt(nlohmann::json(patch_val)),
        });
      }
    } else {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure, "Field 'overrides' on nested prefab entity " +
                                                 std::to_string(entity_index) +
                                                 " must be a JSON array or object"});
    }
  }

  /* Also allow inline `"components"` on a nested prefab node to act as
     root-level component overrides on the nested instance, matching
     TypeRegistry::ReadComponent's envelope and schema-version rules. */
  if (ent_json.contains("components")) {
    const auto &comps = ent_json.at("components");
    if (!comps.is_object()) {
      return std::unexpected(Error{ErrorCategory::ParseFailure,
                                   "Field 'components' on nested prefab entity " +
                                       std::to_string(entity_index) + " must be a JSON object"});
    }
    for (const auto &[comp_name, comp_entry] : comps.items()) {
      if (!comp_entry.is_object()) {
        return std::unexpected(Error{ErrorCategory::ParseFailure,
                                     "Component '" + comp_name + "' on nested prefab entity " +
                                         std::to_string(entity_index) + " must be a JSON object"});
      }
      const serialize::ComponentTypeDesc *type = registry.Find(comp_name);
      const bool has_only_envelope_keys =
          std::all_of(comp_entry.items().begin(), comp_entry.items().end(),
                      [](const auto &kv) { return kv.key() == "data" || kv.key() == "version"; });
      const bool looks_like_data_envelope =
          has_only_envelope_keys && comp_entry.contains("data") &&
          (comp_entry.contains("version") || !type || type->FindField("data") == nullptr);
      if (looks_like_data_envelope && !comp_entry.at("data").is_object()) {
        return std::unexpected(Error{ErrorCategory::ParseFailure,
                                     "Component override '" + comp_name +
                                         "' on nested prefab entity " +
                                         std::to_string(entity_index) + " must be a JSON object"});
      }
      const bool wrapped = looks_like_data_envelope && comp_entry.at("data").is_object();
      const bool has_version = comp_entry.contains("version") &&
                               (wrapped || !type || type->FindField("version") == nullptr);
      if (has_version) {
        Result<u32> version = ParseOverrideSchemaVersion(comp_entry.at("version"), comp_name);
        MOSAIC_TRY(version);
        if (type && *version > type->schema_version) {
          return std::unexpected(Error{ErrorCategory::UnsupportedFormat,
                                       "Unsupported future schema version v" +
                                           std::to_string(*version) + " for component '" +
                                           comp_name + "' (supported max: v" +
                                           std::to_string(type->schema_version) + ")"});
        }
      }

      nlohmann::json patch;
      if (wrapped) {
        patch = comp_entry.at("data");
      } else {
        patch = comp_entry;
        if (has_version) {
          patch.erase("version");
        }
      }
      if (!patch.is_object()) {
        return std::unexpected(Error{ErrorCategory::ParseFailure,
                                     "Component override '" + comp_name +
                                         "' on nested prefab entity " +
                                         std::to_string(entity_index) + " must be a JSON object"});
      }
      out.push_back(PrefabOverride{
          .target_entity_name = {},
          .component_name = comp_name,
          .patch = JsonAccess::Adopt(std::move(patch)),
      });
    }
  }

  return out;
}

void CollectSubtreeDeterministic(const mosaic::ecs::World &world, mosaic::ecs::Entity root,
                                 std::unordered_set<u64> &visited,
                                 std::vector<mosaic::ecs::Entity> &out) {
  if (!world.IsValid(root)) {
    return;
  }
  const std::size_t max_steps = static_cast<std::size_t>(world.EntityCount());
  if (max_steps == 0u) {
    return;
  }

  std::vector<mosaic::ecs::Entity> stack;
  stack.push_back(root);
  std::vector<mosaic::ecs::Entity> children;
  std::unordered_set<u64> sibling_visited;
  std::size_t steps = 0u;

  while (!stack.empty() && steps < max_steps) {
    const mosaic::ecs::Entity current = stack.back();
    stack.pop_back();
    if (!world.IsValid(current)) {
      continue;
    }
    if (!visited.insert(EntityKey(current)).second) {
      continue;
    }
    ++steps;
    out.push_back(current);

    const auto *hi = world.TryGet<mosaic::ecs::HierarchyComponent>(current);
    if (!hi || !hi->first_child.IsValid()) {
      continue;
    }

    children.clear();
    sibling_visited.clear();
    mosaic::ecs::Entity child = hi->first_child;
    while (child.IsValid() && world.IsValid(child) && children.size() < max_steps) {
      if (!sibling_visited.insert(EntityKey(child)).second) {
        break;
      }
      children.push_back(child);
      const auto *child_hi = world.TryGet<mosaic::ecs::HierarchyComponent>(child);
      child = child_hi ? child_hi->next_sibling : mosaic::ecs::InvalidEntity;
    }
    for (auto it = children.rbegin(); it != children.rend(); ++it) {
      stack.push_back(*it);
    }
  }
}

[[nodiscard]] std::vector<JsonView>
PatchViews(const std::vector<const PrefabOverride *> &overrides) {
  std::vector<JsonView> views;
  views.reserve(overrides.size());
  for (const PrefabOverride *ov : overrides)
    views.push_back(ov->patch.View());
  return views;
}

struct InstantiationContext {
  mosaic::ecs::World &world;
  const PrefabRegistry &prefabs;
  const TypeRegistry &registry;
  std::vector<mosaic::ecs::Entity> all_spawned;
  std::vector<std::string> active_stack;
  size_t expansions = 0;
  u32 max_nesting_depth = 16u;
};

[[nodiscard]] Result<PrefabInstanceResult>
InstantiatePrefabRecursive(InstantiationContext &ctx, std::string_view prefab_id,
                           const PrefabInstanceOptions &options, u32 depth) {
  if (prefab_id.empty()) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "Prefab id cannot be empty"});
  }

  if (++ctx.expansions > 4096 || depth > 128)
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument, "Prefab expansion budget exceeded"});
  for (const std::string &active : ctx.active_stack) {
    if (active == prefab_id) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument,
                "Cyclic prefab reference detected for '" + std::string(prefab_id) + "'"});
    }
  }
  if (depth > ctx.max_nesting_depth) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument, "Prefab nesting depth exceeded max_nesting_depth (" +
                                                  std::to_string(ctx.max_nesting_depth) + ") at '" +
                                                  std::string(prefab_id) + "'"});
  }

  const PrefabAsset *asset = ctx.prefabs.FindPrefab(prefab_id);
  if (!asset) {
    return std::unexpected(Error{ErrorCategory::FileNotFound,
                                 "Prefab '" + std::string(prefab_id) + "' is not registered"});
  }
  const nlohmann::json &document = JsonAccess::Raw(asset->document);
  if (!document.is_object()) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure,
              "Prefab '" + std::string(prefab_id) + "' document must be a JSON object"});
  }
  if (!document.contains("entities") || !document.at("entities").is_array()) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure, "Prefab '" + std::string(prefab_id) +
                                               "' document must contain an 'entities' "
                                               "array"});
  }

  const auto &entities_json = document.at("entities");
  if (entities_json.empty()) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure,
              "Prefab '" + std::string(prefab_id) + "' must contain at least one entity"});
  }

  for (std::size_t i = 0u; i < options.overrides.size(); ++i) {
    const PrefabOverride &ov = options.overrides[i];
    if (ov.component_name.empty()) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument,
                "PrefabOverride " + std::to_string(i) + " component_name cannot be empty"});
    }
    if (!ov.patch.IsObject()) {
      return std::unexpected(Error{ErrorCategory::ParseFailure,
                                   "PrefabOverride " + std::to_string(i) + " for component '" +
                                       ov.component_name + "' patch must be a JSON object"});
    }
  }

  ctx.active_stack.emplace_back(prefab_id);
  struct StackPopGuard {
    std::vector<std::string> &stack;
    ~StackPopGuard() { stack.pop_back(); }
  } pop_guard{ctx.active_stack};

  const std::size_t slot_count = entities_json.size();
  std::vector<mosaic::ecs::Entity> slot_entities(slot_count, mosaic::ecs::InvalidEntity);
  std::vector<std::string> relative_names(slot_count);
  mosaic::base::StringMap<std::size_t> name_to_slot;
  name_to_slot.reserve(slot_count);
  std::vector<bool> override_matched(options.overrides.size(), false);
  std::vector<EntityReference> references;

  PrefabInstanceResult result{};
  result.entities.reserve(slot_count);

  std::unordered_map<std::string_view, std::vector<std::size_t>> name_to_slots;
  name_to_slots.reserve(slot_count);

  /* Pass 1: Validate entity entries and collect authored relative names so
     both overrides and parent links can resolve deterministically. */
  for (std::size_t i = 0u; i < slot_count; ++i) {
    const auto &ent_json = entities_json[i];
    if (!ent_json.is_object()) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure, "Prefab '" + std::string(prefab_id) + "' entity " +
                                                 std::to_string(i) + " must be a JSON object"});
    }
    relative_names[i] = ExtractRelativeEntityName(ent_json);
    if (!relative_names[i].empty()) {
      name_to_slot.try_emplace(relative_names[i], i);
      name_to_slots[relative_names[i]].push_back(i);
    }
  }

  /* Pre-bucket overrides by target slot and component name in O(M) to avoid
     O(N*M) linear scans across entities and components. */
  std::vector<std::vector<const PrefabOverride *>> slot_override_lists(slot_count);
  std::vector<std::unordered_map<std::string_view, std::vector<const PrefabOverride *>>>
      slot_comp_overrides(slot_count);
  for (std::size_t oi = 0u; oi < options.overrides.size(); ++oi) {
    const PrefabOverride &ov = options.overrides[oi];
    if (ov.target_entity_name.empty()) {
      slot_override_lists[0].push_back(&ov);
      slot_comp_overrides[0][ov.component_name].push_back(&ov);
      override_matched[oi] = true;
    } else {
      const auto it = name_to_slots.find(ov.target_entity_name);
      if (it != name_to_slots.end()) {
        for (const std::size_t target_slot : it->second) {
          slot_override_lists[target_slot].push_back(&ov);
          slot_comp_overrides[target_slot][ov.component_name].push_back(&ov);
        }
        override_matched[oi] = true;
      }
    }
  }

  /* Pass 2: Spawn each slot (either a regular entity or a nested prefab). */
  for (std::size_t i = 0u; i < slot_count; ++i) {
    const auto &ent_json = entities_json[i];
    const std::string &rel_name = relative_names[i];
    const auto &slot_overrides = slot_override_lists[i];
    const auto &comp_override_map = slot_comp_overrides[i];

    if (ent_json.contains("prefab") && !ent_json.at("prefab").is_null()) {
      if (!ent_json.at("prefab").is_string() || ent_json.at("prefab").get<std::string>().empty()) {
        return std::unexpected(
            Error{ErrorCategory::ParseFailure, "Field 'prefab' on entity " + std::to_string(i) +
                                                   " in prefab '" + std::string(prefab_id) +
                                                   "' must be a non-empty string"});
      }
      const std::string child_prefab_id = ent_json.at("prefab").get<std::string>();

      Result<std::vector<PrefabOverride>> node_overrides =
          ParseNodeOverrides(ent_json, i, ctx.registry);
      if (!node_overrides) {
        return std::unexpected(std::move(node_overrides.error()));
      }

      PrefabInstanceOptions nested_opts{};
      nested_opts.name_prefix = options.name_prefix;
      nested_opts.max_nesting_depth = ctx.max_nesting_depth;
      nested_opts.overrides = std::move(*node_overrides);

      for (const PrefabOverride *ov : slot_overrides) {
        nested_opts.overrides.push_back(PrefabOverride{
            .target_entity_name = {},
            .component_name = ov->component_name,
            .patch = ov->patch,
        });
      }

      const core::JsonFieldView placement[] = {
          core::MakeJsonFieldView("position", nested_opts.position),
          core::MakeJsonFieldView("rotation", nested_opts.rotation),
          core::MakeJsonFieldView("scale", nested_opts.scale),
      };
      MOSAIC_TRY(core::ReadJsonObject(placement, JsonAccess::ViewOf(ent_json), "prefab"));
      nested_opts.override_position |= ent_json.contains("position");
      nested_opts.override_rotation |= ent_json.contains("rotation");
      nested_opts.override_scale |= ent_json.contains("scale");

      Result<PrefabInstanceResult> nested_res =
          InstantiatePrefabRecursive(ctx, child_prefab_id, nested_opts, depth + 1u);
      if (!nested_res) {
        return std::unexpected(std::move(nested_res.error()));
      }

      slot_entities[i] = nested_res->root;
      result.migrations_applied += nested_res->migrations_applied;
      for (const mosaic::ecs::Entity e : nested_res->entities) {
        result.entities.push_back(e);
      }
      continue;
    }

    if (ctx.all_spawned.size() >= 100'000)
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Prefab entity budget exceeded"});
    const mosaic::ecs::Entity entity = ctx.world.Create();
    ctx.all_spawned.push_back(entity);
    slot_entities[i] = entity;
    result.entities.push_back(entity);

    std::unordered_set<std::string, mosaic::base::TransparentStringHash,
                       mosaic::base::TransparentStringEqual>
        applied_components;

    if (ent_json.contains("components")) {
      const auto &comps_json = ent_json.at("components");
      if (!comps_json.is_object()) {
        return std::unexpected(
            Error{ErrorCategory::ParseFailure, "Prefab '" + std::string(prefab_id) + "' entity " +
                                                   std::to_string(i) +
                                                   " field 'components' must be an "
                                                   "object"});
      }

      for (const auto &[comp_name, comp_entry] : comps_json.items()) {
        const auto ov_it = comp_override_map.find(comp_name);
        Result<u32> migrated = ctx.registry.ReadComponent(
            ctx.world, entity, comp_name, JsonAccess::ViewOf(comp_entry),
            ov_it != comp_override_map.end() ? PatchViews(ov_it->second) : std::vector<JsonView>{},
            &references);
        MOSAIC_TRY(migrated);
        result.migrations_applied += *migrated;
        applied_components.insert(comp_name);
      }
    }

    /* Apply overrides for components that were not originally authored on this
       entity in the prefab document. */
    for (const PrefabOverride *ov : slot_overrides) {
      if (applied_components.contains(ov->component_name)) {
        continue;
      }
      /* An override authors the component at its current schema version. */
      const serialize::ComponentTypeDesc *type = ctx.registry.Find(ov->component_name);
      JsonValue entry = JsonAccess::Adopt(nlohmann::json{
          {"version", type ? type->schema_version : 1u}, {"data", nlohmann::json::object()}});
      const auto bucket_it = comp_override_map.find(ov->component_name);
      MOSAIC_TRY(ctx.registry.ReadComponent(ctx.world, entity, ov->component_name, entry.View(),
                                            bucket_it != comp_override_map.end()
                                                ? PatchViews(bucket_it->second)
                                                : std::vector<JsonView>{},
                                            &references));
      applied_components.insert(ov->component_name);
    }

    /* Apply optional name prefix after component deserialization. */
    if (!options.name_prefix.empty()) {
      if (auto *nc = ctx.world.TryGet<mosaic::ecs::NameComponent>(entity)) {
        const std::string prefixed = options.name_prefix + std::string(nc->Get());
        nc->Set(prefixed);
      } else if (!rel_name.empty()) {
        auto &added_nc = ctx.world.Add<mosaic::ecs::NameComponent>(entity);
        added_nc.Set(options.name_prefix + rel_name);
      }
    }
  }

  for (std::size_t oi = 0u; oi < options.overrides.size(); ++oi) {
    if (!override_matched[oi]) {
      return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                   "PrefabOverride target entity '" +
                                       options.overrides[oi].target_entity_name +
                                       "' not found in prefab '" + std::string(prefab_id) + "'"});
    }
  }

  /* Pass 3: Link the entities of this prefab. */
  MOSAIC_TRY(LinkEntities(ctx.world, ctx.registry, entities_json, {slot_entities, name_to_slot},
                          references));

  result.root = slot_entities[0];

  /* Link root under options.parent if requested. */
  if (options.parent.IsValid()) {
    if (!mosaic::world::TrySetParent(ctx.world, result.root, options.parent)) {
      return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                   "Failed to parent prefab root under "
                                   "options.parent"});
    }
  }

  /* Apply root transform overrides if requested. */
  if (options.override_position || options.override_rotation || options.override_scale) {
    auto &tc = ctx.world.Has<mosaic::ecs::TransformComponent>(result.root)
                   ? ctx.world.Get<mosaic::ecs::TransformComponent>(result.root)
                   : mosaic::ecs::AddTransform(ctx.world, result.root);
    if (options.override_position) {
      tc.position = options.position;
    }
    if (options.override_rotation) {
      tc.rotation = options.rotation;
    }
    if (options.override_scale) {
      tc.scale = options.scale;
    }
    tc.use_local_matrix = false;
    tc.dirty = true;
  }

  return result;
}

} /* anonymous namespace */

VoidResult PrefabRegistry::RegisterPrefab(std::string id, JsonValue document) {
  if (id.empty()) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "Prefab id cannot be empty"});
  }
  if (!document.IsObject()) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure, "Prefab '" + id + "' document must be a JSON object"});
  }
  if (const auto entities = document.Find("entities"); entities && !entities->IsArray()) {
    return std::unexpected(Error{ErrorCategory::ParseFailure,
                                 "Prefab '" + id + "' field 'entities' must be an array"});
  }
  if (prefabs_.contains(id)) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument, "Prefab '" + id + "' is already registered"});
  }

  PrefabAsset asset{
      .id = id,
      .document = std::move(document),
  };
  prefabs_.emplace(std::move(id), std::move(asset));
  return {};
}

bool PrefabRegistry::UnregisterPrefab(std::string_view id) {
  const auto it = prefabs_.find(id);
  if (it == prefabs_.end()) {
    return false;
  }
  prefabs_.erase(it);
  return true;
}

const PrefabAsset *PrefabRegistry::FindPrefab(std::string_view id) const noexcept {
  const auto it = prefabs_.find(id);
  if (it == prefabs_.end()) {
    return nullptr;
  }
  return &it->second;
}

std::size_t PrefabRegistry::Count() const noexcept { return prefabs_.size(); }

void PrefabRegistry::Clear() noexcept { prefabs_.clear(); }

Result<PrefabAsset> CreatePrefabFromSubtree(const mosaic::ecs::World &world,
                                            mosaic::ecs::Entity root, std::string id,
                                            const TypeRegistry &registry) {
  if (id.empty()) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "Prefab id cannot be empty"});
  }
  if (!world.IsValid(root)) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "Prefab root entity is invalid"});
  }

  std::vector<mosaic::ecs::Entity> subtree;
  std::unordered_set<u64> visited;
  CollectSubtreeDeterministic(world, root, visited, subtree);

  Result<JsonValue> doc = SerializeScene(world, subtree, registry);
  if (!doc) {
    return std::unexpected(std::move(doc.error()));
  }

  return PrefabAsset{
      .id = std::move(id),
      .document = std::move(*doc),
  };
}

Result<PrefabInstanceResult> InstantiatePrefab(mosaic::ecs::World &world,
                                               std::string_view prefab_id,
                                               const PrefabRegistry &prefabs,
                                               const TypeRegistry &registry,
                                               const PrefabInstanceOptions &options) {
  if (options.parent.IsValid() && !world.IsValid(options.parent)) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument, "Prefab options.parent entity is invalid"});
  }

  InstantiationContext ctx{
      .world = world,
      .prefabs = prefabs,
      .registry = registry,
      .all_spawned = {},
      .active_stack = {},
      .max_nesting_depth = options.max_nesting_depth,
  };

  Result<PrefabInstanceResult> res = InstantiatePrefabRecursive(ctx, prefab_id, options, 0u);
  if (!res) {
    RollbackEntities(world, ctx.all_spawned);
    return std::unexpected(std::move(res.error()));
  }
  return res;
}

} /* namespace mosaic::scene */
