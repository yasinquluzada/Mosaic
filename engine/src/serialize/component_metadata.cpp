#include <mosaic/base/logging.hpp>
#include <mosaic/core/module_id.hpp>
#include <mosaic/ecs/components_core.hpp>
#include <mosaic/serialize/component_metadata.hpp>

#include <algorithm>
#include <cstring>
#include <queue>
#include <unordered_set>

namespace mosaic::serialize {

namespace {

MOSAIC_LOG_CATEGORY(LogSerialize, "Serialize", ::mosaic::logging::Priority::Trace);

/* Blob wire format [Header][BlobField × field_count][u32
 * strtbl_size][strtbl][records] Records are fixed-stride; stored sizes:
 * String/Path -> u32 string-table offset, EntityRef -> u32 index + u32 version,
 * everything else -> in-memory size. Offset 0 in the string table is the empty
 * string. */

constexpr u32 kBlobVersion = 2; /* v2 adds the trailing variable region for Array fields */

struct BlobHeader {
  u32 version;
  u32 field_count;
  u32 record_count;
  u32 stride;
  u64 schema_hash;
};

struct BlobField {
  u64 name_hash;
  u8 type; /* ComponentFieldType */
  u8 _pad;
  u16 stored_size;
  u32 offset; /* inside a record */
};
static_assert(sizeof(BlobField) == 16);

u16 StoredSizeFor(const ComponentFieldDesc &f) {
  switch (f.type) {
  case ComponentFieldType::String:
  case ComponentFieldType::Path:
    return 4u; /* string-table offset */
  case ComponentFieldType::Array:
    return 4u; /* offset into the var region */
  case ComponentFieldType::EntityRef:
    return 8u;
  case ComponentFieldType::Enum:
    return 8u; /* u64 enumerator name hash */
  default:
    return static_cast<u16>(f.size);
  }
}

void PutBytes(std::vector<u8> &v, const void *src, u64 n) {
  if (n == 0u || src == nullptr)
    return;
  const u64 at = v.size();
  v.resize(at + n);
  std::memcpy(v.data() + at, src, n);
}

} /* anonymous namespace */

VoidResult SchemaMigratorRegistry::Register(std::string_view component_name, u32 from_version,
                                            u32 to_version, ComponentMigratorFn fn) {
  if (component_name.empty()) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "Component name cannot be empty"});
  }
  if (!fn) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument, "Migrator callback cannot be null"});
  }
  if (from_version == to_version) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "Migration from_version and to_version must differ for '" +
                                     std::string(component_name) + "'"});
  }

  auto comp_it = edges_.find(component_name);
  if (comp_it == edges_.end()) {
    comp_it = edges_
                  .emplace(std::string(component_name),
                           std::unordered_map<u32, std::vector<MigrationEdge>>{})
                  .first;
  }
  auto &outgoing = comp_it->second[from_version];
  for (const MigrationEdge &edge : outgoing) {
    if (edge.to_version == to_version) {
      return std::unexpected(Error{
          ErrorCategory::InvalidArgument,
          "Duplicate schema migrator registered for '" + std::string(component_name) + "' (v" +
              std::to_string(from_version) + " -> v" + std::to_string(to_version) + ")"});
    }
  }

  outgoing.push_back(MigrationEdge{to_version, CurrentModuleId(), std::move(fn)});
  return {};
}

Result<SchemaMigratorRegistry::MigrationPlan>
SchemaMigratorRegistry::ResolveMigrationPath(std::string_view component_name, u32 current_version,
                                             u32 target_version) const {
  if (component_name.empty()) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "Component name cannot be empty"});
  }
  if (current_version == target_version) {
    return MigrationPlan{};
  }

  const auto comp_it = edges_.find(component_name);
  if (comp_it == edges_.end()) {
    return std::unexpected(Error{
        ErrorCategory::UnsupportedFormat,
        "No schema migrators registered for component '" + std::string(component_name) + "' (v" +
            std::to_string(current_version) + " -> v" + std::to_string(target_version) + ")"});
  }

  const auto &graph = comp_it->second;

  struct ParentLink {
    u32 from_version = 0u;
    const MigrationEdge *edge = nullptr;
  };

  std::queue<u32> frontier;
  std::unordered_set<u32> visited;
  std::unordered_map<u32, ParentLink> parent;

  frontier.push(current_version);
  visited.insert(current_version);

  bool found = false;
  while (!frontier.empty() && !found) {
    const u32 ver = frontier.front();
    frontier.pop();

    const auto from_it = graph.find(ver);
    if (from_it == graph.end())
      continue;

    for (const MigrationEdge &edge : from_it->second) {
      if (visited.contains(edge.to_version))
        continue;
      visited.insert(edge.to_version);
      parent.emplace(edge.to_version, ParentLink{ver, &edge});
      if (edge.to_version == target_version) {
        found = true;
        break;
      }
      frontier.push(edge.to_version);
    }
  }

  if (!found) {
    /* Distinguish an unreachable cycle from a plain missing step using 3-color
       DFS over the subgraph reachable from `current_version`. */
    std::unordered_map<u32, u8> color; /* 0 = unvisited, 1 = visiting, 2 = done */
    auto has_cycle = [&](auto &self, u32 node) -> bool {
      color[node] = 1u;
      const auto it = graph.find(node);
      if (it != graph.end()) {
        for (const MigrationEdge &edge : it->second) {
          const u8 c = color[edge.to_version];
          if (c == 1u)
            return true;
          if (c == 0u && self(self, edge.to_version))
            return true;
        }
      }
      color[node] = 2u;
      return false;
    };

    if (has_cycle(has_cycle, current_version)) {
      return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                   "Schema migration cycle detected for component '" +
                                       std::string(component_name) + "' while migrating v" +
                                       std::to_string(current_version) + " -> v" +
                                       std::to_string(target_version)});
    }

    return std::unexpected(Error{
        ErrorCategory::UnsupportedFormat,
        "Missing schema migration step for component '" + std::string(component_name) + "' (v" +
            std::to_string(current_version) + " -> v" + std::to_string(target_version) + ")"});
  }

  MigrationPlan plan;
  for (u32 cursor = target_version; cursor != current_version;) {
    const ParentLink &link = parent.at(cursor);
    plan.push_back(link.edge->fn);
    cursor = link.from_version;
  }
  std::reverse(plan.begin(), plan.end());
  return plan;
}

Result<u32> SchemaMigratorRegistry::Migrate(std::string_view component_name, u32 current_version,
                                            u32 target_version, JsonValue &component_json) const {
  Result<MigrationPlan> plan =
      ResolveMigrationPath(component_name, current_version, target_version);
  if (!plan) {
    return std::unexpected(std::move(plan.error()));
  }
  JsonValue migrated = component_json;
  for (const ComponentMigratorFn &fn : *plan) {
    VoidResult step = fn(migrated);
    if (!step) {
      return std::unexpected(std::move(step.error()));
    }
  }
  component_json = std::move(migrated);
  return static_cast<u32>(plan->size());
}

void SchemaMigratorRegistry::UnregisterModule(u16 module_id) {
  for (auto &[name, versions] : edges_) {
    for (auto &[from, outgoing] : versions) {
      std::erase_if(outgoing, [module_id](const MigrationEdge &edge) {
        return edge.owner_module == module_id;
      });
    }
  }
}

void SaveComponentsToBlob(ecs::World &world, const ComponentTypeDesc &desc, std::vector<u8> &out) {
  out.clear();
  const bool is_tag = desc.is_tag || (desc.fields.empty() && desc.size <= 1u);
  if ((!is_tag && !desc.get_const && !desc.get) || !desc.entities)
    return;
  const std::vector<ecs::Entity> entities = desc.entities(world);
  if (entities.empty())
    return;

  std::vector<BlobField> fields;
  fields.reserve(desc.fields.size());
  u32 stride = 0;
  for (const ComponentFieldDesc &f : desc.fields) {
    BlobField bf = {};
    bf.name_hash = f.name_hash;
    bf.type = static_cast<u8>(f.type);
    bf.stored_size = StoredSizeFor(f);
    bf.offset = stride;
    stride += bf.stored_size;
    fields.push_back(bf);
  }
  stride = (stride + 3u) & ~3u;
  if (stride == 0 && !is_tag)
    return; /* opaque type - nothing to capture */

  std::vector<u8> strtbl;
  strtbl.push_back('\0'); /* offset 0 = empty */
  const auto intern = [&strtbl](const std::string &s) -> u32 {
    if (s.empty())
      return 0;
    const u32 off = static_cast<u32>(strtbl.size());
    strtbl.insert(strtbl.end(), s.begin(), s.end());
    strtbl.push_back('\0');
    return off;
  };

  /* Variable region for Array fields: each entry is [u32 len][codec bytes]; the
     field's fixed 4-byte slot stores the entry's offset here. */
  std::vector<u8> varblob;

  std::vector<ecs::Entity> owners;
  owners.reserve(entities.size());
  std::vector<u8> records;
  records.reserve(entities.size() * stride);
  u32 record_count = 0;
  for (const ecs::Entity e : entities) {
    const u8 *obj = nullptr;
    if (!is_tag) {
      const void *raw_obj = desc.get_const ? desc.get_const(world, e) : desc.get(world, e);
      obj = static_cast<const u8 *>(raw_obj);
      if (!obj)
        continue;
    }
    owners.push_back(e);

    const u64 base = records.size();
    if (stride > 0u)
      records.resize(base + stride, 0u);
    for (u64 i = 0; i < fields.size(); ++i) {
      const ComponentFieldDesc &f = desc.fields[i];
      const BlobField &bf = fields[i];
      u8 *dst = records.data() + base + bf.offset;
      switch (f.type) {
      case ComponentFieldType::String:
      case ComponentFieldType::Path: {
        const auto *s = reinterpret_cast<const std::string *>(obj + f.offset);
        const u32 off = intern(*s);
        std::memcpy(dst, &off, 4);
        break;
      }
      case ComponentFieldType::EntityRef: {
        const auto *ent = reinterpret_cast<const ecs::Entity *>(obj + f.offset);
        std::memcpy(dst, &ent->index, 4);
        std::memcpy(dst + 4, &ent->version, 4);
        break;
      }
      case ComponentFieldType::Enum: {
        const u64 hash = f.enum_hash ? f.enum_hash(obj + f.offset) : 0u;
        std::memcpy(dst, &hash, 8);
        break;
      }
      case ComponentFieldType::Array: {
        const u32 var_off = static_cast<u32>(varblob.size());
        std::vector<u8> tmp;
        /* nullptr remap: raw index+version is valid within one session. */
        if (f.array_write)
          f.array_write(obj + f.offset, tmp, nullptr);
        const u32 len = static_cast<u32>(tmp.size());
        PutBytes(varblob, &len, 4);
        PutBytes(varblob, tmp.data(), tmp.size());
        std::memcpy(dst, &var_off, 4);
        break;
      }
      default:
        std::memcpy(dst, obj + f.offset, bf.stored_size);
        break;
      }
    }
    /* Owners are stored in a parallel list to keep field offsets
     * table-relative. */
    ++record_count;
  }

  BlobHeader hdr = {};
  hdr.version = kBlobVersion;
  hdr.field_count = static_cast<u32>(fields.size());
  hdr.record_count = record_count;
  hdr.stride = stride;
  hdr.schema_hash = desc.schema_hash;

  PutBytes(out, &hdr, sizeof(hdr));
  PutBytes(out, fields.data(), fields.size() * sizeof(BlobField));
  const u32 strtbl_size = static_cast<u32>(strtbl.size());
  PutBytes(out, &strtbl_size, 4);
  PutBytes(out, strtbl.data(), strtbl.size());
  PutBytes(out, owners.data(), owners.size() * sizeof(ecs::Entity));
  PutBytes(out, records.data(), records.size());
  const u32 varblob_size = static_cast<u32>(varblob.size());
  PutBytes(out, &varblob_size, 4);
  PutBytes(out, varblob.data(), varblob.size());
}

u32 LoadComponentsFromBlob(ecs::World &world, const ComponentTypeDesc &desc,
                           std::span<const u8> blob) {
  if (blob.size() < sizeof(BlobHeader) || !desc.add)
    return 0;

  BlobHeader hdr = {};
  std::memcpy(&hdr, blob.data(), sizeof(hdr));
  if (hdr.version != kBlobVersion)
    return 0;

  u64 at = sizeof(BlobHeader);
  const u64 fields_bytes = static_cast<u64>(hdr.field_count) * sizeof(BlobField);
  if (at + fields_bytes + 4 > blob.size())
    return 0;

  std::vector<BlobField> fields(hdr.field_count);
  std::memcpy(fields.data(), blob.data() + at, fields_bytes);
  at += fields_bytes;

  u32 strtbl_size = 0;
  std::memcpy(&strtbl_size, blob.data() + at, 4);
  at += 4;
  if (strtbl_size > blob.size() - at)
    return 0;
  const char *strtbl = reinterpret_cast<const char *>(blob.data() + at);
  at += strtbl_size;

  const u64 owners_bytes = static_cast<u64>(hdr.record_count) * sizeof(ecs::Entity);
  if (at > blob.size() || owners_bytes > blob.size() - at ||
      (hdr.stride && hdr.record_count > (blob.size() - at - owners_bytes) / hdr.stride))
    return 0;
  const u8 *owners_raw = blob.data() + at;
  at += owners_bytes;
  const u8 *records = blob.data() + at;
  at += static_cast<u64>(hdr.record_count) * hdr.stride;

  /* Trailing variable region for Array fields (absent -> no array data to
   * restore). */
  u32 varblob_size = 0;
  const u8 *varblob = nullptr;
  if (at < blob.size()) {
    if (blob.size() - at < 4u)
      return 0;
    std::memcpy(&varblob_size, blob.data() + at, 4);
    at += 4;
    if (varblob_size > blob.size() - at)
      return 0;
    varblob = blob.data() + at;
  }

  const u64 max_decoded_bytes =
      std::min<u64>(512u * 1024u * 1024u, std::max<u64>(1u * 1024u * 1024u, blob.size() * 8u));
  u64 decoded_bytes = 0u;
  const auto charge_bytes = [&](u64 bytes) noexcept -> bool {
    if (bytes > max_decoded_bytes - decoded_bytes)
      return false;
    decoded_bytes += bytes;
    return true;
  };

  /* Reject duplicate field hashes or overlapping non-zero stored offsets. */
  {
    std::unordered_set<u64> seen_hashes;
    seen_hashes.reserve(fields.size());
    std::vector<std::pair<u64, u64>> occupied_ranges;
    occupied_ranges.reserve(fields.size());
    for (const BlobField &bf : fields) {
      if (!seen_hashes.insert(bf.name_hash).second)
        return 0;
      if (bf.stored_size == 0u)
        continue;
      const u64 start = bf.offset;
      const u64 end = start + bf.stored_size;
      if (end > hdr.stride)
        return 0;
      for (const auto &[s, e] : occupied_ranges) {
        if (start < e && s < end)
          return 0;
      }
      occupied_ranges.emplace_back(start, end);
    }
  }

  /* Use precomputed field_map for O(1) lookup (fallback local map only if caller
     passed an unregistered manual ComponentTypeDesc with an unbuilt field_map). */
  std::unordered_map<u64, std::size_t> fallback_field_map;
  const std::unordered_map<u64, std::size_t> *lookup_map = &desc.field_map;
  if (desc.field_map.size() != desc.fields.size()) {
    fallback_field_map.reserve(desc.fields.size());
    for (std::size_t i = 0u; i < desc.fields.size(); ++i) {
      fallback_field_map.try_emplace(desc.fields[i].name_hash, i);
    }
    lookup_map = &fallback_field_map;
  }
  for (const BlobField &bf : fields) {
    const auto it = lookup_map->find(bf.name_hash);
    if (it != lookup_map->end() && static_cast<u8>(desc.fields[it->second].type) != bf.type)
      LOG_WARN(LogSerialize, "Field '{}.{}' changed its type; its saved values are dropped",
               desc.stable_name, desc.fields[it->second].name);
  }

  u32 applied = 0;
  for (u32 n = 0; n < hdr.record_count; ++n) {
    ecs::Entity owner{};
    std::memcpy(&owner, owners_raw + static_cast<u64>(n) * sizeof(ecs::Entity),
                sizeof(ecs::Entity));
    if (!world.IsValid(owner))
      continue;

    u8 *obj = static_cast<u8 *>(desc.add(world, owner));
    if (!obj)
      continue;

    const u8 *rec = records + static_cast<u64>(n) * hdr.stride;
    bool record_ok = true;
    for (const BlobField &bf : fields) {
      if (static_cast<u64>(bf.offset) + bf.stored_size > hdr.stride)
        continue;

      /* Match by name hash in O(1) against the CURRENT field table; tolerate
       * removed/renamed fields (skip) and type changes (skip on mismatch). */
      const auto fit = lookup_map->find(bf.name_hash);
      const ComponentFieldDesc *f = (fit != lookup_map->end() && fit->second < desc.fields.size())
                                        ? &desc.fields[fit->second]
                                        : nullptr;
      if (!f || static_cast<u8>(f->type) != bf.type)
        continue;

      const u8 *src = rec + bf.offset;
      switch (f->type) {
      case ComponentFieldType::String:
      case ComponentFieldType::Path: {
        if (bf.stored_size < 4u)
          break;
        u32 off = 0;
        std::memcpy(&off, src, 4);
        auto *s = reinterpret_cast<std::string *>(obj + f->offset);
        std::string decoded;
        if (off && off < strtbl_size) {
          const char *start = strtbl + off;
          const void *nul = std::memchr(start, '\0', strtbl_size - off);
          if (nul) {
            const u64 len = static_cast<u64>(static_cast<const char *>(nul) - start);
            if (!charge_bytes(len)) {
              record_ok = false;
              break;
            }
            decoded.assign(start, static_cast<std::size_t>(len));
          }
        }
        *s = std::move(decoded);
        break;
      }
      case ComponentFieldType::EntityRef: {
        if (bf.stored_size < 8u)
          break;
        ecs::Entity ent;
        std::memcpy(&ent.index, src, 4);
        std::memcpy(&ent.version, src + 4, 4);
        *reinterpret_cast<ecs::Entity *>(obj + f->offset) = ent;
        break;
      }
      case ComponentFieldType::Enum: {
        if (bf.stored_size == 8u && f->enum_from_hash) {
          u64 hash = 0u;
          std::memcpy(&hash, src, 8);
          if (hash != 0u)
            f->enum_from_hash(obj + f->offset, hash);
        }
        break;
      }
      case ComponentFieldType::Array: {
        if (bf.stored_size < 4u || !f->array_read || !varblob) {
          record_ok = false;
          break;
        }
        u32 var_off = 0;
        std::memcpy(&var_off, src, 4);
        if (var_off > varblob_size || 4u > varblob_size - var_off) {
          record_ok = false;
          break;
        }
        u32 len = 0;
        std::memcpy(&len, varblob + var_off, 4);
        if (len > varblob_size - var_off - 4u) {
          record_ok = false;
          break;
        }
        if (!charge_bytes(len)) {
          record_ok = false;
          break;
        }
        if (!f->array_read(obj + f->offset, varblob + var_off + 4, len, nullptr)) {
          record_ok = false;
        }
        break;
      }
      case ComponentFieldType::Bool:
        /* Any other byte is not a bool value; the field keeps its default. */
        if (bf.stored_size == 1u && *src <= 1u)
          std::memcpy(obj + f->offset, src, 1u);
        break;
      default:
        /* Reject size-mismatched POD/Blob fields instead of truncating and
           corrupting struct memory; leave the field default-initialized. */
        if (bf.stored_size != f->size)
          break;
        std::memcpy(obj + f->offset, src, f->size);
        if (desc.type_id == ecs::ComponentIdFor<ecs::NameComponent>() && f->name == "name" &&
            f->size > 0u) {
          (obj + f->offset)[f->size - 1u] = 0u;
        }
        break;
      }
      if (!record_ok)
        break;
    }
    if (!record_ok)
      return applied;
    ++applied;
  }
  return applied;
}

} /* namespace mosaic::serialize */
