#include "document_links.hpp"

#include <string>
#include <utility>

#include <mosaic/ecs/relations.hpp>
#include <mosaic/ecs/world_hierarchy.hpp>

namespace mosaic::scene {

using mosaic::detail::JsonAccess;

namespace {

[[nodiscard]] std::string SafeJsonSnippet(const nlohmann::json &value) {
  std::string out = value.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  constexpr std::size_t kMaxSnippetBytes = 128u;
  if (out.size() > kMaxSnippetBytes) {
    out.resize(kMaxSnippetBytes);
    out += "...";
  }
  return out;
}

[[nodiscard]] Result<ecs::Entity>
Resolve(const nlohmann::json &target, const DocumentEntities &document, const std::string &what) {
  if (target.is_number_integer()) {
    /* A negative index becomes one that is out of range. */
    const u64 index = target.get<u64>();
    if (index < document.entities.size())
      return document.entities[static_cast<size_t>(index)];
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 what + " index " + SafeJsonSnippet(target) + " is out of range"});
  }
  if (target.is_string()) {
    const auto it = document.names.find(target.get_ref<const std::string &>());
    if (it != document.names.end())
      return document.entities[it->second];
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 what + " names an unknown entity " + SafeJsonSnippet(target)});
  }
  return std::unexpected(Error{ErrorCategory::ParseFailure,
                               what + " must be null, an entity index, or an entity name"});
}

[[nodiscard]] VoidResult LinkRelations(ecs::World &world, const serialize::TypeRegistry &registry,
                                       const nlohmann::json &relations, ecs::Entity source,
                                       const DocumentEntities &document, const std::string &where) {
  if (!relations.is_object())
    return std::unexpected(
        Error{ErrorCategory::ParseFailure, "Field 'relations'" + where + " must be an object"});
  for (const auto &[name, targets] : relations.items()) {
    const serialize::RelationTypeDesc *relation = registry.FindRelation(name);
    if (!relation || relation->relation_id == ecs::RelationIdFor<ecs::ChildOf>()) {
      return std::unexpected(
          Error{ErrorCategory::UnsupportedFormat, "Unknown scene relation '" + name + "'" + where});
    }
    if (!targets.is_array())
      return std::unexpected(Error{ErrorCategory::ParseFailure,
                                   "Relation '" + name + "'" + where + " must be an array"});
    for (const nlohmann::json &value : targets) {
      Result<ecs::Entity> target = Resolve(value, document, "Relation '" + name + "'" + where);
      MOSAIC_TRY(target);
      world.AddRelationById(relation->relation_id, source, *target);
    }
  }
  return {};
}

} /* anonymous namespace */

VoidResult LinkEntities(ecs::World &world, const serialize::TypeRegistry &registry,
                        const nlohmann::json &entities_json, const DocumentEntities &document,
                        std::span<const EntityReference> references) {
  for (size_t i = 0u; i < entities_json.size(); ++i) {
    const nlohmann::json &entry = entities_json[i];
    const std::string where = " on entity " + std::to_string(i);
    if (const auto it = entry.find("parent"); it != entry.end() && !it->is_null()) {
      Result<ecs::Entity> parent = Resolve(*it, document, "Parent" + where);
      MOSAIC_TRY(parent);
      if (!world::TrySetParent(world, document.entities[i], *parent)) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument,
                  "Invalid parent hierarchy" + where + " (self-parent or cycle detected)"});
      }
    }
    if (const auto it = entry.find("relations"); it != entry.end())
      MOSAIC_TRY(LinkRelations(world, registry, *it, document.entities[i], document, where));
  }

  /* Component storage may move until every component exists, so fields are set last. */
  for (const EntityReference &reference : references) {
    Result<ecs::Entity> target =
        Resolve(JsonAccess::Raw(reference.target), document,
                "Field '" + reference.type->stable_name + "." + reference.field->name + "'");
    MOSAIC_TRY(target);
    auto *component = static_cast<u8 *>(reference.type->get(world, reference.owner));
    if (component == nullptr) {
      return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                   "Component '" + reference.type->stable_name +
                                       "' was removed before entity reference link resolution"});
    }
    *reinterpret_cast<ecs::Entity *>(component + reference.field->offset) = *target;
  }
  return {};
}

} /* namespace mosaic::scene */
