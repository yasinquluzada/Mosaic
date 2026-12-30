#include <mosaic/serialize/type_registry.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

#include <mosaic/ecs/components_core.hpp>
#include <mosaic/ecs/relations.hpp>

#include <mosaic_internal/json_access.hpp>

namespace mosaic::serialize {

using mosaic::detail::JsonAccess;

namespace {

[[nodiscard]] Error InvalidType(std::string_view stable_name, std::string_view problem) {
  return Error{ErrorCategory::InvalidArgument,
               "Component type '" + std::string(stable_name) + "' " + std::string(problem)};
}

[[nodiscard]] VoidResult ParseMat4(const nlohmann::json &j, std::string_view field_name,
                                   glm::mat4 &out) {
  if (!j.is_array() || j.size() != 16u) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure,
              "Field '" + std::string(field_name) + "' must be an array of 16 numbers"});
  }
  for (size_t col = 0u; col < 4u; ++col) {
    for (size_t row = 0u; row < 4u; ++row) {
      const size_t idx = col * 4u + row;
      if (!j[idx].is_number()) {
        return std::unexpected(
            Error{ErrorCategory::ParseFailure, "Field '" + std::string(field_name) + "' element " +
                                                   std::to_string(idx) + " must be a number"});
      }
      const f64 d = j[idx].get<f64>();
      if (!std::isfinite(d) || std::abs(d) > static_cast<f64>(std::numeric_limits<f32>::max())) {
        return std::unexpected(Error{ErrorCategory::ParseFailure,
                                     "Field '" + std::string(field_name) + "' element " +
                                         std::to_string(idx) + " must be finite and fit in f32"});
      }
      out[static_cast<glm::length_t>(col)][static_cast<glm::length_t>(row)] = static_cast<f32>(d);
    }
  }
  return {};
}

[[nodiscard]] VoidResult DeserializeNameComponent(mosaic::ecs::World &world,
                                                  mosaic::ecs::Entity entity, JsonView view) {
  const nlohmann::json &data = JsonAccess::Raw(view);
  std::string value;
  if (data.is_string()) {
    value = data.get<std::string>();
  } else if (data.is_object() && data.contains("name") && data.at("name").is_string()) {
    value = data.at("name").get<std::string>();
  } else {
    return std::unexpected(Error{ErrorCategory::ParseFailure,
                                 "Component 'name' expects a string or {\"name\": string}"});
  }

  auto &comp = world.Has<mosaic::ecs::NameComponent>(entity)
                   ? world.Get<mosaic::ecs::NameComponent>(entity)
                   : world.Add<mosaic::ecs::NameComponent>(entity);
  comp.Set(value);
  return {};
}

[[nodiscard]] Result<JsonValue> SerializeNameComponent(const mosaic::ecs::World &world,
                                                       mosaic::ecs::Entity entity) {
  const auto *comp = world.TryGet<mosaic::ecs::NameComponent>(entity);
  if (!comp)
    return JsonValue::Null();
  return JsonAccess::Adopt(nlohmann::json{{"name", std::string(comp->Get())}});
}

/* TransformComponent has a hand-written form: a mat4 is not a reflected JSON
   kind, and reading must attach WorldTransformComponent. */
[[nodiscard]] VoidResult DeserializeTransformComponent(mosaic::ecs::World &world,
                                                       mosaic::ecs::Entity entity, JsonView view) {
  mosaic::ecs::TransformComponent parsed{};
  const core::JsonFieldView fields[] = {
      core::MakeJsonFieldView("position", parsed.position),
      core::MakeJsonFieldView("rotation", parsed.rotation),
      core::MakeJsonFieldView("scale", parsed.scale),
      core::MakeJsonFieldView("use_local_matrix", parsed.use_local_matrix),
  };
  MOSAIC_TRY(core::ReadJsonObject(fields, view, "transform"));
  const nlohmann::json &data = JsonAccess::Raw(view);
  if (const auto it = data.find("local_matrix"); it != data.end())
    MOSAIC_TRY(ParseMat4(*it, "transform.local_matrix", parsed.local_matrix));
  parsed.dirty = true;

  auto *existing = world.TryGet<mosaic::ecs::TransformComponent>(entity);
  (existing ? *existing : mosaic::ecs::AddTransform(world, entity)) = parsed;
  return {};
}

[[nodiscard]] Result<JsonValue> SerializeTransformComponent(const mosaic::ecs::World &world,
                                                            mosaic::ecs::Entity entity) {
  const auto *comp = world.TryGet<mosaic::ecs::TransformComponent>(entity);
  if (!comp)
    return JsonValue::Null();

  nlohmann::json out = {
      {"position", nlohmann::json::array({comp->position.x, comp->position.y, comp->position.z})},
      {"rotation", nlohmann::json::array(
                       {comp->rotation.w, comp->rotation.x, comp->rotation.y, comp->rotation.z})},
      {"scale", nlohmann::json::array({comp->scale.x, comp->scale.y, comp->scale.z})},
      {"use_local_matrix", comp->use_local_matrix},
  };

  if (comp->use_local_matrix) {
    nlohmann::json mat = nlohmann::json::array();
    for (glm::length_t col = 0; col < 4; ++col) {
      for (glm::length_t row = 0; row < 4; ++row) {
        mat.push_back(comp->local_matrix[col][row]);
      }
    }
    out["local_matrix"] = std::move(mat);
  }
  return JsonAccess::Adopt(std::move(out));
}

[[nodiscard]] Result<u32> ParseSchemaVersion(const nlohmann::json &v,
                                             std::string_view component_name) {
  if (v.is_number_unsigned()) {
    const u64 raw = v.get<u64>();
    if (raw > std::numeric_limits<u32>::max()) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure,
                "Component '" + std::string(component_name) + "' version exceeds u32 range"});
    }
    return static_cast<u32>(raw);
  }
  if (v.is_number_integer()) {
    const i64 raw = v.get<i64>();
    if (raw < 0 || raw > static_cast<i64>(std::numeric_limits<u32>::max())) {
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

[[nodiscard]] VoidResult ReadReferences(const ComponentTypeDesc &type, ecs::Entity owner,
                                        const nlohmann::json &data,
                                        std::vector<TypeRegistry::EntityReference> *out) {
  if (!data.is_object())
    return {};
  for (const ComponentFieldDesc &field : type.fields) {
    if (field.type != ComponentFieldType::EntityRef)
      continue;
    const auto it = data.find(field.name);
    if (it == data.end() || it->is_null())
      continue;
    if (!out) {
      return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                   "Field '" + type.stable_name + "." + field.name +
                                       "' refers to an entity, which needs a scene or prefab"});
    }
    out->push_back({.owner = owner,
                    .type = &type,
                    .field = &field,
                    .target = JsonAccess::Adopt(nlohmann::json(*it))});
  }
  return {};
}

} /* anonymous namespace */

TypeRegistry::TypeRegistry() {
  /* Core types belong to the engine even when a module constructs the registry. */
  const ModuleScope engine_scope(kEngineModuleId);

  ComponentTypeDesc name =
      DescribeComponent<ecs::NameComponent>("name", "Name", "Core", kCompSnapshot);
  name.read_json = &DeserializeNameComponent;
  name.write_json = &SerializeNameComponent;
  ComponentTypeDesc transform = DescribeComponent<ecs::TransformComponent>(
      "transform", "Transform", "Core", kCompSnapshot | kCompReflectSerialize);
  transform.read_json = &DeserializeTransformComponent;
  transform.write_json = &SerializeTransformComponent;

  (void)Register(std::move(name));
  (void)Register(std::move(transform));
  (void)Register<ecs::WorldTransformComponent>("world_transform", "World Transform", "Core");
  /* Scenes store the hierarchy as each entity's "parent". */
  ComponentTypeDesc hierarchy =
      DescribeComponent<ecs::HierarchyComponent>("hierarchy", "Hierarchy", "Core", 0u);
  hierarchy.read_json = nullptr;
  hierarchy.write_json = nullptr;
  (void)Register(std::move(hierarchy));
  (void)Register<ecs::FolderComponent>("folder", "Folder", "World",
                                       kCompSnapshot | kCompReflectSerialize);
  (void)RegisterRelation<ecs::ChildOf>("mosaic.core.child_of");
}

VoidResult TypeRegistry::Register(ComponentTypeDesc desc) {
  if (desc.stable_name.empty())
    return std::unexpected(InvalidType(desc.stable_name, "has no stable name"));
  if (desc.schema_version == 0u)
    return std::unexpected(InvalidType(desc.stable_name, "needs a schema version of at least 1"));
  if (const ComponentTypeDesc *same = FindById(desc.type_id);
      same && same->stable_name != desc.stable_name) {
    return std::unexpected(
        InvalidType(desc.stable_name, "is already registered as '" + same->stable_name + "'"));
  }
  desc.RebuildFieldMap();
  ecs::BindComponentKey(ecs::MakeComponentKey(desc.stable_name), desc.type_id);

  for (const std::unique_ptr<ComponentTypeDesc> &entry : types_) {
    if (entry->stable_name == desc.stable_name) {
      *entry = std::move(desc);
      return {};
    }
  }
  types_.push_back(std::make_unique<ComponentTypeDesc>(std::move(desc)));
  return {};
}

VoidResult TypeRegistry::RegisterRelation(RelationTypeDesc desc) {
  if (desc.stable_name.empty() || desc.relation_id == ecs::kInvalidRelationId) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "Relation types need a stable name and a valid relation id"});
  }
  for (RelationTypeDesc &entry : relations_) {
    if (entry.stable_name == desc.stable_name) {
      entry = std::move(desc);
      return {};
    }
  }
  relations_.push_back(std::move(desc));
  return {};
}

VoidResult TypeRegistry::RegisterMigrator(std::string_view stable_name, u32 from_version,
                                          u32 to_version, ComponentMigratorFn fn) {
  return migrators_.Register(stable_name, from_version, to_version, std::move(fn));
}

void TypeRegistry::UnregisterModule(u16 module_id) {
  std::erase_if(types_, [module_id](const std::unique_ptr<ComponentTypeDesc> &type) {
    return type->owner_module == module_id;
  });
  std::erase_if(relations_,
                [module_id](const RelationTypeDesc &rel) { return rel.owner_module == module_id; });
  migrators_.UnregisterModule(module_id);
}

void TypeRegistry::UnregisterTypesIf(bool (*pred)(const ComponentTypeDesc &, void *), void *user) {
  if (!pred)
    return;
  std::erase_if(types_, [pred, user](const std::unique_ptr<ComponentTypeDesc> &type) {
    return type && pred(*type, user);
  });
}

const ComponentTypeDesc *TypeRegistry::Find(std::string_view stable_name) const noexcept {
  const auto it = std::ranges::find_if(
      types_, [stable_name](const auto &type) { return type->stable_name == stable_name; });
  return it == types_.end() ? nullptr : it->get();
}

const ComponentTypeDesc *TypeRegistry::FindById(u32 type_id) const noexcept {
  const auto it = std::ranges::find_if(
      types_, [type_id](const auto &type) { return type->type_id == type_id; });
  return it == types_.end() ? nullptr : it->get();
}

const RelationTypeDesc *TypeRegistry::FindRelation(std::string_view stable_name) const noexcept {
  const auto it = std::ranges::find(relations_, stable_name, &RelationTypeDesc::stable_name);
  return it == relations_.end() ? nullptr : &*it;
}

Result<u32> TypeRegistry::ReadComponent(ecs::World &world, ecs::Entity entity,
                                        std::string_view stable_name, JsonView entry,
                                        std::span<const JsonView> patches,
                                        std::vector<EntityReference> *references) const {
  const std::string name(stable_name);
  const ComponentTypeDesc *type = Find(stable_name);
  if (!type) {
    return std::unexpected(
        Error{ErrorCategory::UnsupportedFormat, "Unknown scene component '" + name + "'"});
  }
  if (!type->read_json) {
    return std::unexpected(Error{ErrorCategory::UnsupportedFormat,
                                 "Scene component '" + name + "' has no JSON representation"});
  }
  const nlohmann::json &raw = JsonAccess::Raw(entry);
  if (!raw.is_object()) {
    return std::unexpected(
        Error{ErrorCategory::ParseFailure, "Component '" + name + "' must be a JSON object"});
  }

  const bool has_only_envelope_keys =
      std::all_of(raw.items().begin(), raw.items().end(),
                  [](const auto &kv) { return kv.key() == "data" || kv.key() == "version"; });
  const bool wrapped = raw.contains("data") && raw.at("data").is_object() &&
                       has_only_envelope_keys &&
                       (raw.contains("version") || type->FindField("data") == nullptr);
  const bool has_version =
      raw.contains("version") && (wrapped || type->FindField("version") == nullptr);
  u32 version = 1u;
  if (has_version) {
    Result<u32> parsed = ParseSchemaVersion(raw.at("version"), stable_name);
    MOSAIC_TRY(parsed);
    version = *parsed;
  }
  if (version > type->schema_version) {
    return std::unexpected(Error{ErrorCategory::UnsupportedFormat,
                                 "Unsupported future schema version v" + std::to_string(version) +
                                     " for component '" + name + "' (supported max: v" +
                                     std::to_string(type->schema_version) + ")"});
  }

  const nlohmann::json &payload = wrapped ? raw.at("data") : raw;
  const bool needs_migration = version < type->schema_version;
  /* Decode in place unless the payload has to change first. */
  if (!needs_migration && patches.empty() && (wrapped || !has_version)) {
    MOSAIC_TRY(type->read_json(world, entity, JsonAccess::ViewOf(payload)));
    MOSAIC_TRY(ReadReferences(*type, entity, payload, references));
    return 0u;
  }

  JsonValue edited = JsonAccess::Adopt(nlohmann::json(payload));
  if (!wrapped)
    edited.Erase("version");
  u32 migrations = 0u;
  if (needs_migration) {
    Result<u32> migrated = migrators_.Migrate(stable_name, version, type->schema_version, edited);
    MOSAIC_TRY(migrated);
    migrations = *migrated;
  }
  for (const JsonView &patch : patches)
    JsonAccess::Raw(edited).merge_patch(JsonAccess::Raw(patch));
  MOSAIC_TRY(type->read_json(world, entity, edited.View()));
  MOSAIC_TRY(ReadReferences(*type, entity, JsonAccess::Raw(edited), references));
  return migrations;
}

} /* namespace mosaic::serialize */
