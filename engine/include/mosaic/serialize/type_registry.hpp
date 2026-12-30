#pragma once

// The one table of serializable component and relation types. It drives JSON
// scenes and prefabs, MOSW binary world state, and schema migration.

#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <mosaic/base/defines.hpp>
#include <mosaic/base/error.hpp>
#include <mosaic/base/hash.hpp>
#include <mosaic/base/json.hpp>
#include <mosaic/serialize/component_metadata.hpp>

namespace mosaic::serialize {

/// The table of serializable component and relation types. Provide it on the App so modules
/// register their components on activation and remove them on deactivation. Registers the core
/// components (name, transform, world_transform, hierarchy, folder) and ecs::ChildOf on
/// construction. Component descriptor pointers stay valid until their type is unregistered. Not
/// thread-safe: register before serializing.
class TypeRegistry {
public:
  /// An ecs::Entity field that a document sets, for the caller to resolve once all entities of the
  /// document exist.
  struct EntityReference {
    ecs::Entity owner{};
    const ComponentTypeDesc *type = nullptr;
    const ComponentFieldDesc *field = nullptr;
    JsonValue target{}; ///< As written: an index into the document's entities, or a name.
  };

  MOSAIC_SERIALIZE_API TypeRegistry();

  /// Registering a stable name again refreshes the descriptor in place, as a reloaded module does.
  /// Fails for an empty name, schema version 0, or a component already registered under another
  /// name.
  [[nodiscard]] MOSAIC_SERIALIZE_API VoidResult Register(ComponentTypeDesc desc);

  template <typename T>
  [[nodiscard]] VoidResult Register(std::string_view stable_name, std::string_view display_name,
                                    std::string_view group, u32 flags = kCompSnapshot) {
    return Register(DescribeComponent<T>(stable_name, display_name, group, flags));
  }

  /// Registers or replaces a relation type by stable name. Fails for an empty name or invalid id.
  [[nodiscard]] MOSAIC_SERIALIZE_API VoidResult RegisterRelation(RelationTypeDesc desc);
  template <typename Rel> [[nodiscard]] VoidResult RegisterRelation(std::string_view stable_name) {
    return RegisterRelation(DescribeRelation<Rel>(stable_name));
  }

  /// See SchemaMigratorRegistry::Register().
  [[nodiscard]] MOSAIC_SERIALIZE_API VoidResult RegisterMigrator(std::string_view stable_name,
                                                                 u32 from_version, u32 to_version,
                                                                 ComponentMigratorFn fn);

  /// Drops every type, relation and migrator `module_id` registered. Call before unloading the
  /// module: their callbacks live in its code.
  MOSAIC_SERIALIZE_API void UnregisterModule(u16 module_id);

  /// Drops every type descriptor matching `pred` (for example, callbacks residing inside a library
  /// image about to unload).
  MOSAIC_SERIALIZE_API void UnregisterTypesIf(bool (*pred)(const ComponentTypeDesc &, void *),
                                              void *user);

  [[nodiscard]] MOSAIC_SERIALIZE_API const ComponentTypeDesc *
  /// Descriptor of a component by stable name, or null.
  Find(std::string_view stable_name) const noexcept;
  /// Descriptor of a component by runtime id, or null.
  [[nodiscard]] MOSAIC_SERIALIZE_API const ComponentTypeDesc *FindById(u32 type_id) const noexcept;
  [[nodiscard]] MOSAIC_SERIALIZE_API const RelationTypeDesc *
  /// Descriptor of a relation by stable name, or null; invalidated by registration.
  FindRelation(std::string_view stable_name) const noexcept;

  /// In registration order.
  [[nodiscard]] std::span<const std::unique_ptr<ComponentTypeDesc>> Types() const noexcept {
    return types_;
  }
  [[nodiscard]] std::span<const RelationTypeDesc> Relations() const noexcept { return relations_; }
  [[nodiscard]] const SchemaMigratorRegistry &Migrators() const noexcept { return migrators_; }

  /// Decodes one scene component entry, {"version", "data"} or the bare payload, onto `entity`:
  /// migrates older schema versions, then applies each RFC 7396 patch in order. Returns the number
  /// of migrations applied. Fails with UnsupportedFormat for an unknown type, one without a JSON
  /// form, a newer version or a missing migration path, and ParseFailure for bad data. Appends the
  /// component's entity references to `references`; without it, an entry that has one fails.
  [[nodiscard]] MOSAIC_SERIALIZE_API Result<u32>
  ReadComponent(ecs::World &world, ecs::Entity entity, std::string_view stable_name, JsonView entry,
                std::span<const JsonView> patches = {},
                std::vector<EntityReference> *references = nullptr) const;

private:
  std::vector<std::unique_ptr<ComponentTypeDesc>> types_;
  std::vector<RelationTypeDesc> relations_;
  SchemaMigratorRegistry migrators_;
};

} // namespace mosaic::serialize
