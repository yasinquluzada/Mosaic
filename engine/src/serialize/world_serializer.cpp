#include <mosaic/serialize/world_serializer.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <mosaic/base/hash.hpp>
#include <mosaic/base/logging.hpp>
#include <mosaic/ecs/components_core.hpp>
#include <mosaic/ecs/relations.hpp>
#include <mosaic/ecs/world_hierarchy.hpp>

#include <mosaic_internal/json_access.hpp>

namespace mosaic::serialize {

namespace {

MOSAIC_LOG_CATEGORY(LogSerialize, "Serialize", ::mosaic::logging::Priority::Trace);

constexpr u32 kWorldBlobMagic = 0x57534F4Du; /* "MOSW" little-endian */
constexpr u32 kWorldBlobVersionV1 = 1u;
constexpr u32 kWorldBlobVersion = 2u; /* v2 appends entity relation chunks */
constexpr u32 kInvalidSlot = U32_MAX;
constexpr u32 kMaxEntityCount = 10'000'000u;
constexpr u32 kMaxUnbackedEntityCount = 65'536u;
constexpr u32 kMaxChunkCount = 100'000u;
constexpr u64 kMinComponentChunkBytes = 29u;
constexpr u32 kMaxFieldCount = 4'096u;
constexpr u32 kMaxRelationEdges = 50'000'000u;

[[nodiscard]] bool IsFiniteVec4(const glm::vec4 &v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
}

[[nodiscard]] bool IsValidQuat(const glm::quat &q) noexcept {
  if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w))
    return false;
  const f32 norm = glm::dot(q, q);
  return std::isfinite(norm) && norm >= 1e-12f;
}

/* Whether the `size` bytes at `src` are acceptable for a floating-point field type. */
[[nodiscard]] bool IsValidNumber(ComponentFieldType type, const u8 *src,
                                 std::size_t size) noexcept {
  if (type == ComponentFieldType::F64) {
    f64 v = 0.0;
    std::memcpy(&v, src, std::min(size, sizeof(v)));
    return std::isfinite(v);
  }
  f32 v[4]{};
  std::memcpy(v, src, std::min(size, sizeof(v)));
  if (!IsFiniteVec4({v[0], v[1], v[2], v[3]}))
    return false;
  if (type != ComponentFieldType::Quat)
    return true;
  const f32 norm = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  return std::isfinite(norm) && norm >= 1e-12f;
}

[[nodiscard]] bool IsFiniteMat4(const glm::mat4 &m) noexcept {
  for (int col = 0; col < 4; ++col) {
    if (!IsFiniteVec4(m[col]))
      return false;
  }
  return true;
}

struct WorldBlobHeader {
  u32 magic = kWorldBlobMagic;
  u32 format_version = kWorldBlobVersion;
  u32 entity_count = 0u;
  u32 component_chunk_count = 0u;
  u64 payload_hash = 0u;
};
static_assert(sizeof(WorldBlobHeader) == 24u);

[[nodiscard]] u64 EntityKey(ecs::Entity e) noexcept {
  return (static_cast<u64>(e.index) << 32u) | static_cast<u64>(e.version);
}

void PutBytes(std::vector<u8> &out, const void *src, std::size_t n) {
  if (n == 0u || src == nullptr)
    return;
  const std::size_t at = out.size();
  out.resize(at + n);
  std::memcpy(out.data() + at, src, n);
}

template <typename T> void PutPod(std::vector<u8> &out, const T &val) {
  PutBytes(out, &val, sizeof(T));
}

template <typename T> bool ReadPod(std::span<const u8> buf, std::size_t &cursor, T &out) noexcept {
  if (cursor > buf.size() || sizeof(T) > buf.size() - cursor)
    return false;
  std::memcpy(&out, buf.data() + cursor, sizeof(T));
  cursor += sizeof(T);
  return true;
}

u16 StoredSizeFor(const ComponentFieldDesc &f) noexcept {
  switch (f.type) {
  case ComponentFieldType::String:
  case ComponentFieldType::Path:
  case ComponentFieldType::Array:
    return 4u;
  case ComponentFieldType::EntityRef:
  case ComponentFieldType::Enum:
    return 8u;
  default:
    return static_cast<u16>(f.size);
  }
}

struct ParsedFieldMeta {
  std::string name;
  u64 name_hash = 0u;
  u8 type = 0u;
  u16 stored_size = 0u;
  u32 offset = 0u;
};

struct ParsedComponentChunk {
  std::string stable_name;
  u32 schema_version = 1u;
  u64 schema_hash = 0u;
  u32 stride = 0u;
  std::vector<ParsedFieldMeta> fields;
  const char *strtbl = nullptr;
  u32 strtbl_size = 0u;
  const u8 *owner_slots_raw = nullptr;
  u32 record_count = 0u;
  const u8 *records = nullptr;
  const u8 *varblob = nullptr;
  u32 varblob_size = 0u;
};

struct RelationEdgeSlot {
  u32 source_slot = kInvalidSlot;
  u32 target_slot = kInvalidSlot;
};
static_assert(sizeof(RelationEdgeSlot) == 8u);

struct ParsedRelationChunk {
  std::string stable_name;
  u32 edge_count = 0u;
  const u8 *edges_raw = nullptr;
};

[[nodiscard]] bool IsTagDescriptor(const ComponentTypeDesc &desc) noexcept {
  return desc.is_tag || (desc.fields.empty() && desc.size <= 1u);
}

[[nodiscard]] std::string EncodeHex(const u8 *data, std::size_t len) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.resize(len * 2u);
  for (std::size_t i = 0u; i < len; ++i) {
    out[i * 2u] = kHex[(data[i] >> 4u) & 0x0Fu];
    out[i * 2u + 1u] = kHex[data[i] & 0x0Fu];
  }
  return out;
}

[[nodiscard]] bool DecodeHexNibble(char c, u8 &out) noexcept {
  if (c >= '0' && c <= '9') {
    out = static_cast<u8>(c - '0');
    return true;
  }
  if (c >= 'a' && c <= 'f') {
    out = static_cast<u8>(c - 'a' + 10);
    return true;
  }
  if (c >= 'A' && c <= 'F') {
    out = static_cast<u8>(c - 'A' + 10);
    return true;
  }
  return false;
}

[[nodiscard]] bool DecodeBytePayload(const nlohmann::json &val, std::vector<u8> &out) {
  out.clear();
  if (val.is_string()) {
    const std::string &hex = val.get_ref<const std::string &>();
    if ((hex.size() & 1u) != 0u)
      return false;
    out.resize(hex.size() / 2u);
    for (std::size_t i = 0u; i < out.size(); ++i) {
      u8 hi = 0u;
      u8 lo = 0u;
      if (!DecodeHexNibble(hex[i * 2u], hi) || !DecodeHexNibble(hex[i * 2u + 1u], lo))
        return false;
      out[i] = static_cast<u8>((hi << 4u) | lo);
    }
    return true;
  }
  if (val.is_array()) {
    out.reserve(val.size());
    for (const nlohmann::json &elem : val) {
      if (!elem.is_number_unsigned() && !elem.is_number_integer())
        return false;
      const i64 b = elem.get<i64>();
      if (b < 0 || b > 255)
        return false;
      out.push_back(static_cast<u8>(b));
    }
    return true;
  }
  return false;
}

struct SaveRemapContext {
  const std::unordered_map<u64, u32> *entity_to_slot = nullptr;
};

u32 SaveEntityToSlot(const void *user, ecs::Entity e) {
  if (!e.IsValid() || !user)
    return kInvalidSlot;
  const auto *ctx = static_cast<const SaveRemapContext *>(user);
  const auto it = ctx->entity_to_slot->find(EntityKey(e));
  return it == ctx->entity_to_slot->end() ? kInvalidSlot : it->second;
}

struct LoadRemapContext {
  const std::vector<ecs::Entity> *slot_to_entity = nullptr;
};

ecs::Entity LoadSlotToEntity(const void *user, u32 slot) {
  if (!user || slot == kInvalidSlot)
    return ecs::InvalidEntity;
  const auto *ctx = static_cast<const LoadRemapContext *>(user);
  if (slot >= ctx->slot_to_entity->size())
    return ecs::InvalidEntity;
  return (*ctx->slot_to_entity)[slot];
}

struct DecodedByteBudget {
  u64 used = 0u;
  u64 limit = 0u;

  [[nodiscard]] bool Charge(u64 bytes) noexcept {
    if (bytes > limit - used)
      return false;
    used += bytes;
    return true;
  }
};

[[nodiscard]] bool ReadInternedString(const char *strtbl, u32 strtbl_size, u32 off,
                                      DecodedByteBudget &budget, std::string &out) {
  out.clear();
  if (off == 0u || off >= strtbl_size || !strtbl)
    return true;
  const char *start = strtbl + off;
  const void *nul = std::memchr(start, '\0', strtbl_size - off);
  if (!nul)
    return true;
  const u64 len = static_cast<u64>(static_cast<const char *>(nul) - start);
  if (!budget.Charge(len))
    return false;
  out.assign(start, static_cast<std::size_t>(len));
  return true;
}

[[nodiscard]] bool NarrowJsonToF32(const nlohmann::json &val, f32 &out) {
  if (!val.is_number())
    return false;
  const f64 d = val.get<f64>();
  if (!std::isfinite(d) || std::abs(d) > static_cast<f64>(std::numeric_limits<f32>::max()))
    return false;
  out = static_cast<f32>(d);
  return std::isfinite(out);
}

/* Converts one binary record into a JSON object for SchemaMigratorRegistry
   when loading an older component schema version. */
[[nodiscard]] bool DecodeRecordToJson(const ParsedComponentChunk &chunk, const u8 *rec,
                                      DecodedByteBudget &budget, nlohmann::json &obj) {
  obj = nlohmann::json::object();
  for (const ParsedFieldMeta &bf : chunk.fields) {
    if (bf.name.empty() || static_cast<u64>(bf.offset) + bf.stored_size > chunk.stride)
      continue;
    const u8 *src = rec + bf.offset;
    switch (static_cast<ComponentFieldType>(bf.type)) {
    case ComponentFieldType::F32: {
      if (bf.stored_size == 4u) {
        f32 v = 0.0f;
        std::memcpy(&v, src, 4u);
        obj[bf.name] = v;
      }
      break;
    }
    case ComponentFieldType::F64: {
      if (bf.stored_size == 8u) {
        f64 v = 0.0;
        std::memcpy(&v, src, 8u);
        obj[bf.name] = v;
      }
      break;
    }
    case ComponentFieldType::I8: {
      if (bf.stored_size == 1u) {
        i8 v = 0;
        std::memcpy(&v, src, 1u);
        obj[bf.name] = v;
      }
      break;
    }
    case ComponentFieldType::I16: {
      if (bf.stored_size == 2u) {
        i16 v = 0;
        std::memcpy(&v, src, 2u);
        obj[bf.name] = v;
      }
      break;
    }
    case ComponentFieldType::I32: {
      if (bf.stored_size == 4u) {
        i32 v = 0;
        std::memcpy(&v, src, 4u);
        obj[bf.name] = v;
      }
      break;
    }
    case ComponentFieldType::I64: {
      if (bf.stored_size == 8u) {
        i64 v = 0;
        std::memcpy(&v, src, 8u);
        obj[bf.name] = v;
      }
      break;
    }
    case ComponentFieldType::U8: {
      if (bf.stored_size == 1u) {
        u8 v = 0u;
        std::memcpy(&v, src, 1u);
        obj[bf.name] = v;
      }
      break;
    }
    case ComponentFieldType::U16: {
      if (bf.stored_size == 2u) {
        u16 v = 0u;
        std::memcpy(&v, src, 2u);
        obj[bf.name] = v;
      }
      break;
    }
    case ComponentFieldType::U32: {
      if (bf.stored_size == 4u) {
        u32 v = 0u;
        std::memcpy(&v, src, 4u);
        obj[bf.name] = v;
      }
      break;
    }
    case ComponentFieldType::U64:
    case ComponentFieldType::Enum: {
      if (bf.stored_size == 8u) {
        u64 v = 0u;
        std::memcpy(&v, src, 8u);
        obj[bf.name] = v;
      }
      break;
    }
    case ComponentFieldType::Bool: {
      if (bf.stored_size == 1u) {
        u8 v = 0u;
        std::memcpy(&v, src, 1u);
        /* A byte above 1 stays a number, which the typed apply rejects. */
        obj[bf.name] = v <= 1u ? nlohmann::json(v == 1u) : nlohmann::json(v);
      }
      break;
    }
    case ComponentFieldType::Vec2: {
      if (bf.stored_size == sizeof(glm::vec2)) {
        glm::vec2 v{};
        std::memcpy(&v, src, sizeof(v));
        obj[bf.name] = nlohmann::json::array({v.x, v.y});
      }
      break;
    }
    case ComponentFieldType::Vec3: {
      if (bf.stored_size == sizeof(glm::vec3)) {
        glm::vec3 v{};
        std::memcpy(&v, src, sizeof(v));
        obj[bf.name] = nlohmann::json::array({v.x, v.y, v.z});
      }
      break;
    }
    case ComponentFieldType::Vec4: {
      if (bf.stored_size == sizeof(glm::vec4)) {
        glm::vec4 v{};
        std::memcpy(&v, src, sizeof(v));
        obj[bf.name] = nlohmann::json::array({v.x, v.y, v.z, v.w});
      }
      break;
    }
    case ComponentFieldType::Quat: {
      if (bf.stored_size == sizeof(glm::quat)) {
        glm::quat v{};
        std::memcpy(&v, src, sizeof(v));
        obj[bf.name] = nlohmann::json::array({v.w, v.x, v.y, v.z});
      }
      break;
    }
    case ComponentFieldType::String:
    case ComponentFieldType::Path: {
      if (bf.stored_size >= 4u) {
        u32 off = 0u;
        std::memcpy(&off, src, 4u);
        std::string decoded;
        if (!ReadInternedString(chunk.strtbl, chunk.strtbl_size, off, budget, decoded))
          return false;
        obj[bf.name] = std::move(decoded);
      }
      break;
    }
    case ComponentFieldType::EntityRef: {
      if (bf.stored_size >= 4u) {
        u32 slot = kInvalidSlot;
        std::memcpy(&slot, src, 4u);
        obj[bf.name] = slot;
      }
      break;
    }
    case ComponentFieldType::AssetRef: {
      if (bf.stored_size == sizeof(assets::AssetGuid)) {
        assets::AssetGuid g{};
        std::memcpy(&g, src, sizeof(g));
        obj[bf.name] = g.ToString();
      }
      break;
    }
    case ComponentFieldType::Blob: {
      obj[bf.name] = EncodeHex(src, bf.stored_size);
      break;
    }
    case ComponentFieldType::Array: {
      if (bf.stored_size >= 4u && chunk.varblob) {
        u32 var_off = 0u;
        std::memcpy(&var_off, src, 4u);
        if (static_cast<u64>(var_off) + 4u <= chunk.varblob_size) {
          u32 len = 0u;
          std::memcpy(&len, chunk.varblob + var_off, 4u);
          if (static_cast<u64>(var_off) + 4u + len <= chunk.varblob_size) {
            if (!budget.Charge(static_cast<u64>(len) * 2u))
              return false;
            obj[bf.name] = EncodeHex(chunk.varblob + var_off + 4u, len);
          }
        }
      }
      break;
    }
    default:
      break;
    }
  }
  return true;
}

/* Writes `val` to an integer or enum-sized field, rejecting other JSON kinds and
   values the type cannot hold. */
template <typename T> [[nodiscard]] bool StoreInteger(const nlohmann::json &val, u8 *dst) {
  T out{};
  if (val.is_number_unsigned()) {
    const u64 raw = val.get<u64>();
    if (!std::in_range<T>(raw))
      return false;
    out = static_cast<T>(raw);
  } else if (val.is_number_integer()) {
    const i64 raw = val.get<i64>();
    if (!std::in_range<T>(raw))
      return false;
    out = static_cast<T>(raw);
  } else {
    return false;
  }
  std::memcpy(dst, &out, sizeof(out));
  return true;
}

template <std::size_t N> [[nodiscard]] bool ReadFloats(const nlohmann::json &val, f32 (&out)[N]) {
  if (!val.is_array() || val.size() != N)
    return false;
  for (std::size_t i = 0u; i < N; ++i) {
    if (!NarrowJsonToF32(val[i], out[i]))
      return false;
  }
  return true;
}

/* Applies one migrated JSON value to its field; false when the value's kind or
   range does not fit the field. */
[[nodiscard]] bool ApplyJsonToField(const ComponentFieldDesc &f, u8 *dst, const nlohmann::json &val,
                                    const LoadRemapContext &remap_ctx,
                                    const ecs::codec::CodecEntityRemap &codec_remap,
                                    DecodedByteBudget &budget) {
  switch (f.type) {
  case ComponentFieldType::F32: {
    f32 v = 0.0f;
    if (!NarrowJsonToF32(val, v))
      return false;
    std::memcpy(dst, &v, sizeof(v));
    return true;
  }
  case ComponentFieldType::F64: {
    if (!val.is_number())
      return false;
    const f64 v = val.get<f64>();
    std::memcpy(dst, &v, sizeof(v));
    return std::isfinite(v);
  }
  case ComponentFieldType::I8:
    return StoreInteger<i8>(val, dst);
  case ComponentFieldType::I16:
    return StoreInteger<i16>(val, dst);
  case ComponentFieldType::I32:
    return StoreInteger<i32>(val, dst);
  case ComponentFieldType::I64:
    return StoreInteger<i64>(val, dst);
  case ComponentFieldType::U8:
    return StoreInteger<u8>(val, dst);
  case ComponentFieldType::U16:
    return StoreInteger<u16>(val, dst);
  case ComponentFieldType::U32:
    return StoreInteger<u32>(val, dst);
  case ComponentFieldType::U64:
    return StoreInteger<u64>(val, dst);
  case ComponentFieldType::Bool: {
    if (!val.is_boolean())
      return false;
    const bool v = val.get<bool>();
    std::memcpy(dst, &v, sizeof(v));
    return true;
  }
  case ComponentFieldType::Vec2: {
    f32 c[2];
    if (!ReadFloats(val, c))
      return false;
    const glm::vec2 v{c[0], c[1]};
    std::memcpy(dst, &v, sizeof(v));
    return true;
  }
  case ComponentFieldType::Vec3: {
    f32 c[3];
    if (!ReadFloats(val, c))
      return false;
    const glm::vec3 v{c[0], c[1], c[2]};
    std::memcpy(dst, &v, sizeof(v));
    return true;
  }
  case ComponentFieldType::Vec4: {
    f32 c[4];
    if (!ReadFloats(val, c))
      return false;
    const glm::vec4 v{c[0], c[1], c[2], c[3]};
    std::memcpy(dst, &v, sizeof(v));
    return true;
  }
  case ComponentFieldType::Quat: {
    f32 c[4];
    if (!ReadFloats(val, c))
      return false;
    const glm::quat v{c[0], c[1], c[2], c[3]};
    std::memcpy(dst, &v, sizeof(v));
    return IsValidQuat(v);
  }
  case ComponentFieldType::String:
  case ComponentFieldType::Path: {
    if (!val.is_string())
      return false;
    const std::string &s = val.get_ref<const std::string &>();
    if (!budget.Charge(s.size()))
      return false;
    *reinterpret_cast<std::string *>(dst) = s;
    return true;
  }
  case ComponentFieldType::EntityRef: {
    u32 slot = kInvalidSlot;
    u8 bytes[sizeof(slot)];
    if (!StoreInteger<u32>(val, bytes))
      return false;
    std::memcpy(&slot, bytes, sizeof(slot));
    *reinterpret_cast<ecs::Entity *>(dst) = LoadSlotToEntity(&remap_ctx, slot);
    return true;
  }
  case ComponentFieldType::Enum: {
    /* A string is a name from a migrator, or the bytes of an enum that was not reflected yet and
       that no migrator converted. Untouched records carry the name hash; an enumerator this build
       no longer has keeps the field's default. */
    if (val.is_string()) {
      if (!f.enum_from_hash || !f.enum_hash)
        return false;
      const u64 hash = ComponentNameHash(val.get_ref<const std::string &>());
      f.enum_from_hash(dst, hash);
      return f.enum_hash(dst) == hash;
    }
    if (!val.is_number_unsigned() || !f.enum_from_hash || !f.enum_hash)
      return false;
    const u64 hash = val.get<u64>();
    f.enum_from_hash(dst, hash);
    if (f.enum_hash(dst) != hash)
      LOG_WARN(LogSerialize,
               "Enum field '{}' has a saved value without a name here; using the default", f.name);
    return true;
  }
  case ComponentFieldType::AssetRef: {
    assets::AssetGuid guid{};
    if (!val.is_string() ||
        !TextCodec<assets::AssetGuid>::Read(val.get_ref<const std::string &>(), guid))
      return false;
    std::memcpy(dst, &guid, sizeof(guid));
    return true;
  }
  case ComponentFieldType::Blob: {
    std::vector<u8> bytes;
    if (!DecodeBytePayload(val, bytes) || bytes.size() != f.size)
      return false;
    std::memcpy(dst, bytes.data(), f.size);
    return true;
  }
  case ComponentFieldType::Array: {
    std::vector<u8> bytes;
    if (!f.array_read || !DecodeBytePayload(val, bytes))
      return false;
    if (!budget.Charge(bytes.size()))
      return false;
    return bytes.empty() || f.array_read(dst, bytes.data(), bytes.size(), &codec_remap);
  }
  }
  return false;
}

/* Applies migrated JSON fields onto a default-constructed component instance.
   Missing fields keep their default. */
[[nodiscard]] bool ApplyJsonToComponent(const ComponentTypeDesc &desc, u8 *obj,
                                        const nlohmann::json &j, const LoadRemapContext &remap_ctx,
                                        const ecs::codec::CodecEntityRemap &codec_remap,
                                        DecodedByteBudget &budget) {
  if (!j.is_object())
    return false;
  for (const ComponentFieldDesc &f : desc.fields) {
    const auto it = j.find(f.name);
    if (it != j.end() && !ApplyJsonToField(f, obj + f.offset, *it, remap_ctx, codec_remap, budget))
      return false;
  }
  return true;
}

/* Brings restored HierarchyComponent links and ChildOf edges into agreement.
   `child_of[slot]` is the parent named by that entity's ChildOf edge, if any. */
[[nodiscard]] VoidResult RestoreHierarchy(ecs::World &world, std::span<const ecs::Entity> entities,
                                          std::span<const ecs::Entity> child_of) {
  const auto torn = [](const char *problem) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, problem});
  };

  u64 linked = 0u;
  for (const ecs::Entity e : entities) {
    auto *link = world.TryGet<ecs::HierarchyComponent>(e);
    if (!link)
      continue;
    if (link->parent.IsValid())
      ++linked;
    else
      link->next_sibling = ecs::InvalidEntity;
  }

  /* Every linked entity must appear exactly once in its parent's child list.
     Members name their list's owner as parent, so equal totals prove it. */
  u64 listed = 0u;
  for (const ecs::Entity e : entities) {
    const auto *link = world.TryGetConst<ecs::HierarchyComponent>(e);
    for (ecs::Entity child = link ? link->first_child : ecs::InvalidEntity; child.IsValid();) {
      const auto *child_link = world.TryGetConst<ecs::HierarchyComponent>(child);
      if (!child_link || child_link->parent != e || ++listed > linked)
        return torn("Torn sibling list in world blob hierarchy");
      child = child_link->next_sibling;
    }
  }
  if (listed != linked)
    return torn("Hierarchy child missing from its parent's list in world blob");

  /* Depth below a root is bounded by the link count; exceeding it is a cycle.
     `rooted` keeps the walk linear over the whole world. */
  std::unordered_set<u64> rooted;
  std::vector<u64> path;
  for (const ecs::Entity e : entities) {
    path.clear();
    for (ecs::Entity at = e; at.IsValid() && !rooted.contains(EntityKey(at));) {
      path.push_back(EntityKey(at));
      if (path.size() > linked + 1u)
        return torn("Cyclic hierarchy in world blob");
      const auto *link = world.TryGetConst<ecs::HierarchyComponent>(at);
      at = link ? link->parent : ecs::InvalidEntity;
    }
    rooted.insert(path.begin(), path.end());
  }

  /* Reverse order: TrySetParent pushes at the head of the child list. */
  for (std::size_t slot = entities.size(); slot-- > 0u;) {
    const auto *link = world.TryGetConst<ecs::HierarchyComponent>(entities[slot]);
    const ecs::Entity parent = link ? link->parent : ecs::InvalidEntity;
    if (parent.IsValid()) {
      if (child_of[slot].IsValid() && child_of[slot] != parent)
        return torn("ChildOf relation contradicts HierarchyComponent in world blob");
      world.AddRelation<ecs::ChildOf>(entities[slot], parent);
    } else if (child_of[slot].IsValid() &&
               !world::TrySetParent(world, entities[slot], child_of[slot])) {
      return torn("Cyclic ChildOf relation in world blob");
    }
  }
  return {};
}

using SlotLinks = std::map<u32, ecs::HierarchyComponent>;

/* The hierarchy links a load would leave behind, so that a world and its restored copy save the
   same bytes: roots have no sibling, and an entity with only a ChildOf edge is linked at the head
   of its parent's child list, in the order RestoreHierarchy uses. */
[[nodiscard]] SlotLinks CanonicalLinks(const ecs::World &world,
                                       std::span<const ecs::Entity> entities,
                                       const std::unordered_map<u64, u32> &entity_to_slot) {
  SlotLinks links;
  for (u32 slot = 0u; slot < static_cast<u32>(entities.size()); ++slot) {
    const auto *stored = world.TryGetConst<ecs::HierarchyComponent>(entities[slot]);
    if (!stored)
      continue;
    ecs::HierarchyComponent &link = links.emplace(slot, *stored).first->second;
    if (!entity_to_slot.contains(EntityKey(link.parent))) {
      link.parent = ecs::InvalidEntity;
      link.next_sibling = ecs::InvalidEntity;
    }
  }
  for (u32 slot = static_cast<u32>(entities.size()); slot-- > 0u;) {
    const auto existing = links.find(slot);
    if (existing != links.end() && existing->second.parent.IsValid())
      continue;
    const std::span<const ecs::Entity> targets = world.Targets<ecs::ChildOf>(entities[slot]);
    if (targets.empty())
      continue;
    const auto parent = entity_to_slot.find(EntityKey(targets.front()));
    if (parent == entity_to_slot.end())
      continue;
    ecs::HierarchyComponent &up = links[parent->second];
    ecs::HierarchyComponent &link = links[slot];
    link.parent = targets.front();
    link.next_sibling = up.first_child;
    up.first_child = entities[slot];
  }
  return links;
}

void RollbackEntities(ecs::World &world, std::span<const ecs::Entity> entities) noexcept {
  for (auto it = entities.rbegin(); it != entities.rend(); ++it) {
    if (world.IsValid(*it))
      world.Destroy(*it);
  }
}

} /* anonymous namespace */

void SaveWorldToBlob(const ecs::World &world, const TypeRegistry &registry,
                     std::vector<u8> &out_blob) {
  out_blob.clear();

  /* Collect and deterministically order all alive entities into slots 0..N-1. */
  const std::span<const ecs::Entity> alive_span = world.Entities();
  std::vector<ecs::Entity> sorted_entities(alive_span.begin(), alive_span.end());
  std::sort(sorted_entities.begin(), sorted_entities.end(),
            [](ecs::Entity a, ecs::Entity b) noexcept {
              return a.index != b.index ? a.index < b.index : a.version < b.version;
            });

  std::unordered_map<u64, u32> entity_to_slot;
  entity_to_slot.reserve(sorted_entities.size());
  for (u32 slot = 0u; slot < static_cast<u32>(sorted_entities.size()); ++slot) {
    entity_to_slot.emplace(EntityKey(sorted_entities[slot]), slot);
  }

  const SaveRemapContext remap_ctx{.entity_to_slot = &entity_to_slot};
  const ecs::codec::CodecEntityRemap codec_remap{
      .to_slot = &SaveEntityToSlot,
      .to_entity = nullptr,
      .user = &remap_ctx,
  };

  /* Deterministic component ordering by stable_name. */
  std::vector<const ComponentTypeDesc *> ordered_types;
  ordered_types.reserve(registry.Types().size());
  for (const std::unique_ptr<ComponentTypeDesc> &type : registry.Types()) {
    const ComponentTypeDesc &desc = *type;
    const bool is_tag = IsTagDescriptor(desc);
    if (desc.stable_name.empty() || !desc.entities)
      continue;
    if (!is_tag && (desc.fields.empty() || !desc.get_const))
      continue;
    ordered_types.push_back(&desc);
  }
  std::sort(ordered_types.begin(), ordered_types.end(),
            [](const ComponentTypeDesc *a, const ComponentTypeDesc *b) {
              return a->stable_name < b->stable_name;
            });

  std::vector<u8> body;
  u32 chunk_count = 0u;
  const SlotLinks links = CanonicalLinks(world, sorted_entities, entity_to_slot);
  const ecs::WorldTransformComponent identity_transform{};

  for (const ComponentTypeDesc *desc : ordered_types) {
    const bool is_hierarchy = desc->type_id == ecs::ComponentIdFor<ecs::HierarchyComponent>();
    const bool is_world_transform =
        desc->type_id == ecs::ComponentIdFor<ecs::WorldTransformComponent>();

    /* Sort owners by dense slot index for deterministic binary output. */
    std::vector<std::pair<u32, ecs::Entity>> slot_owners;
    const auto add_owner = [&](ecs::Entity e) {
      if (const auto it = entity_to_slot.find(EntityKey(e)); it != entity_to_slot.end())
        slot_owners.emplace_back(it->second, e);
    };
    if (is_hierarchy) {
      for (const auto &[slot, link] : links)
        slot_owners.emplace_back(slot, sorted_entities[slot]);
    } else {
      for (const ecs::Entity e : desc->entities(world))
        add_owner(e);
    }
    /* A load gives every transform a world transform. */
    if (is_world_transform) {
      for (auto [e, transform] : world.View<const ecs::TransformComponent>()) {
        if (!world.Has<ecs::WorldTransformComponent>(e))
          add_owner(e);
      }
    }
    if (slot_owners.empty())
      continue;
    std::sort(slot_owners.begin(), slot_owners.end(),
              [](const auto &a, const auto &b) noexcept { return a.first < b.first; });

    u32 stride = 0u;
    std::vector<u32> field_offsets;
    std::vector<u16> field_stored_sizes;
    field_offsets.reserve(desc->fields.size());
    field_stored_sizes.reserve(desc->fields.size());
    for (const ComponentFieldDesc &f : desc->fields) {
      const u16 stored = StoredSizeFor(f);
      field_offsets.push_back(stride);
      field_stored_sizes.push_back(stored);
      stride += stored;
    }
    const bool is_tag = IsTagDescriptor(*desc);
    stride = (stride + 3u) & ~3u;
    if (stride == 0u && !is_tag)
      continue;

    std::vector<u8> strtbl;
    strtbl.push_back('\0'); /* offset 0 = empty string */
    const auto intern = [&strtbl](const std::string &s) -> u32 {
      if (s.empty())
        return 0u;
      const u32 off = static_cast<u32>(strtbl.size());
      strtbl.insert(strtbl.end(), s.begin(), s.end());
      strtbl.push_back('\0');
      return off;
    };

    std::vector<u8> varblob;
    std::vector<u32> owner_slots;
    owner_slots.reserve(slot_owners.size());
    std::vector<u8> records;
    records.reserve(slot_owners.size() * stride);

    for (const auto &[slot_idx, e] : slot_owners) {
      const u8 *obj = nullptr;
      if (is_hierarchy) {
        obj = reinterpret_cast<const u8 *>(&links.at(slot_idx));
      } else if (!is_tag) {
        obj = static_cast<const u8 *>(desc->get_const(world, e));
        if (!obj && is_world_transform)
          obj = reinterpret_cast<const u8 *>(&identity_transform);
        if (!obj)
          continue;
      }

      owner_slots.push_back(slot_idx);
      if (stride == 0u)
        continue;
      const std::size_t base = records.size();
      records.resize(base + stride, 0u);

      for (std::size_t fi = 0u; fi < desc->fields.size(); ++fi) {
        const ComponentFieldDesc &f = desc->fields[fi];
        u8 *dst = records.data() + base + field_offsets[fi];
        switch (f.type) {
        case ComponentFieldType::String:
        case ComponentFieldType::Path: {
          const auto *s = reinterpret_cast<const std::string *>(obj + f.offset);
          const u32 off = intern(*s);
          std::memcpy(dst, &off, 4u);
          break;
        }
        case ComponentFieldType::EntityRef: {
          const auto *ent = reinterpret_cast<const ecs::Entity *>(obj + f.offset);
          const u32 target_slot = SaveEntityToSlot(&remap_ctx, *ent);
          const u32 marker = ecs::codec::kCodecSlotVersion;
          std::memcpy(dst, &target_slot, 4u);
          std::memcpy(dst + 4u, &marker, 4u);
          break;
        }
        case ComponentFieldType::Enum: {
          const u64 hash = f.enum_hash ? f.enum_hash(obj + f.offset) : 0u;
          std::memcpy(dst, &hash, 8u);
          break;
        }
        case ComponentFieldType::Array: {
          const u32 var_off = static_cast<u32>(varblob.size());
          std::vector<u8> tmp;
          if (f.array_write)
            f.array_write(obj + f.offset, tmp, &codec_remap);
          const u32 len = static_cast<u32>(tmp.size());
          PutPod(varblob, len);
          PutBytes(varblob, tmp.data(), tmp.size());
          std::memcpy(dst, &var_off, 4u);
          break;
        }
        default:
          std::memcpy(dst, obj + f.offset, field_stored_sizes[fi]);
          break;
        }
      }
    }

    if (owner_slots.empty())
      continue;

    /* Emit component chunk header + field table + payload. */
    const u32 name_len = static_cast<u32>(desc->stable_name.size());
    PutPod(body, name_len);
    PutBytes(body, desc->stable_name.data(), name_len);
    PutPod(body, desc->schema_version);
    PutPod(body, desc->schema_hash);
    PutPod(body, stride);

    const u32 field_count = static_cast<u32>(desc->fields.size());
    PutPod(body, field_count);
    for (std::size_t fi = 0u; fi < desc->fields.size(); ++fi) {
      const ComponentFieldDesc &f = desc->fields[fi];
      const u32 fname_len = static_cast<u32>(f.name.size());
      PutPod(body, f.name_hash);
      PutPod(body, fname_len);
      PutBytes(body, f.name.data(), fname_len);
      const u8 type_byte = static_cast<u8>(f.type);
      PutPod(body, type_byte);
      PutPod(body, field_stored_sizes[fi]);
      PutPod(body, field_offsets[fi]);
    }

    const u32 strtbl_size = static_cast<u32>(strtbl.size());
    PutPod(body, strtbl_size);
    PutBytes(body, strtbl.data(), strtbl.size());

    const u32 record_count = static_cast<u32>(owner_slots.size());
    PutPod(body, record_count);
    PutBytes(body, owner_slots.data(), owner_slots.size() * sizeof(u32));
    PutBytes(body, records.data(), records.size());

    const u32 varblob_size = static_cast<u32>(varblob.size());
    PutPod(body, varblob_size);
    PutBytes(body, varblob.data(), varblob.size());

    ++chunk_count;
  }

  /* Deterministic entity relation serialization (v2 trailing section). */
  std::vector<const RelationTypeDesc *> ordered_relations;
  ordered_relations.reserve(registry.Relations().size());
  for (const RelationTypeDesc &rel : registry.Relations()) {
    if (rel.stable_name.empty() || rel.relation_id == ecs::kInvalidRelationId)
      continue;
    ordered_relations.push_back(&rel);
  }
  std::sort(ordered_relations.begin(), ordered_relations.end(),
            [](const RelationTypeDesc *a, const RelationTypeDesc *b) {
              return a->stable_name < b->stable_name;
            });

  struct EmittedRelationChunk {
    std::string_view stable_name;
    std::vector<RelationEdgeSlot> edges;
  };
  std::vector<EmittedRelationChunk> emitted_relations;
  emitted_relations.reserve(ordered_relations.size());

  for (const RelationTypeDesc *rel : ordered_relations) {
    std::vector<RelationEdgeSlot> edges;
    for (u32 src_slot = 0u; src_slot < static_cast<u32>(sorted_entities.size()); ++src_slot) {
      const std::span<const ecs::Entity> targets =
          world.TargetsById(rel->relation_id, sorted_entities[src_slot]);
      for (const ecs::Entity target : targets) {
        const auto tit = entity_to_slot.find(EntityKey(target));
        if (tit != entity_to_slot.end()) {
          edges.push_back(RelationEdgeSlot{src_slot, tit->second});
        }
      }
    }
    if (rel->relation_id == ecs::RelationIdFor<ecs::ChildOf>()) {
      for (const auto &[slot, link] : links) {
        if (const auto parent = entity_to_slot.find(EntityKey(link.parent));
            parent != entity_to_slot.end())
          edges.push_back(RelationEdgeSlot{slot, parent->second});
      }
    }
    if (edges.empty())
      continue;
    std::sort(edges.begin(), edges.end(),
              [](const RelationEdgeSlot &a, const RelationEdgeSlot &b) noexcept {
                return a.source_slot != b.source_slot ? a.source_slot < b.source_slot
                                                      : a.target_slot < b.target_slot;
              });
    edges.erase(std::unique(edges.begin(), edges.end(),
                            [](const RelationEdgeSlot &a, const RelationEdgeSlot &b) noexcept {
                              return a.source_slot == b.source_slot &&
                                     a.target_slot == b.target_slot;
                            }),
                edges.end());
    emitted_relations.push_back(EmittedRelationChunk{rel->stable_name, std::move(edges)});
  }

  const u32 relation_chunk_count = static_cast<u32>(emitted_relations.size());
  PutPod(body, relation_chunk_count);
  for (const EmittedRelationChunk &rc : emitted_relations) {
    const u32 rname_len = static_cast<u32>(rc.stable_name.size());
    PutPod(body, rname_len);
    PutBytes(body, rc.stable_name.data(), rname_len);
    const u32 edge_count = static_cast<u32>(rc.edges.size());
    PutPod(body, edge_count);
    PutBytes(body, rc.edges.data(), rc.edges.size() * sizeof(RelationEdgeSlot));
  }

  WorldBlobHeader hdr{};
  hdr.entity_count = static_cast<u32>(sorted_entities.size());
  hdr.component_chunk_count = chunk_count;
  hdr.payload_hash = base::Fnv1a64Bytes(body.data(), body.size());

  out_blob.reserve(sizeof(WorldBlobHeader) + body.size());
  PutPod(out_blob, hdr);
  PutBytes(out_blob, body.data(), body.size());
}

Result<WorldLoadSummary> LoadWorldFromBlob(ecs::World &world, const TypeRegistry &registry,
                                           std::span<const u8> blob) {
  if (blob.size() < sizeof(WorldBlobHeader)) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "World blob truncated"});
  }

  WorldBlobHeader hdr{};
  std::memcpy(&hdr, blob.data(), sizeof(WorldBlobHeader));
  if (hdr.magic != kWorldBlobMagic) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "Invalid world blob magic"});
  }
  if (hdr.format_version < kWorldBlobVersionV1 || hdr.format_version > kWorldBlobVersion) {
    return std::unexpected(
        Error{ErrorCategory::UnsupportedFormat, "Unsupported world blob format version"});
  }
  if (hdr.entity_count > kMaxEntityCount || hdr.component_chunk_count > kMaxChunkCount) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument, "World blob header counts exceed limits"});
  }

  const std::span<const u8> body = blob.subspan(sizeof(WorldBlobHeader));
  const u64 actual_hash = base::Fnv1a64Bytes(body.data(), body.size());
  if (actual_hash != hdr.payload_hash) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "World blob checksum mismatch"});
  }

  /* Guard against small-blob allocation bombs: allow up to
     kMaxUnbackedEntityCount bare entities, and require at least 4 bytes of
     payload per additional entity. Likewise require each component chunk to fit
     its minimum header footprint inside `body`. */
  const u64 max_justified_entities =
      static_cast<u64>(kMaxUnbackedEntityCount) + (body.size() / sizeof(u32));
  if (hdr.entity_count > max_justified_entities) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "World blob entity count exceeds payload-justified limit"});
  }
  if (static_cast<u64>(hdr.component_chunk_count) * kMinComponentChunkBytes > body.size()) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "World blob component chunk count exceeds payload size"});
  }

  /* Pass 1: Parse and bounds-check every chunk before mutating `world`. */
  std::vector<ParsedComponentChunk> chunks;
  chunks.reserve(hdr.component_chunk_count);
  std::size_t cursor = 0u;

  for (u32 ci = 0u; ci < hdr.component_chunk_count; ++ci) {
    ParsedComponentChunk chunk{};
    u32 name_len = 0u;
    if (!ReadPod(body, cursor, name_len) || name_len == 0u || name_len > body.size() - cursor) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Truncated component chunk name"});
    }
    chunk.stable_name.assign(reinterpret_cast<const char *>(body.data() + cursor), name_len);
    cursor += name_len;

    u32 field_count = 0u;
    if (!ReadPod(body, cursor, chunk.schema_version) || !ReadPod(body, cursor, chunk.schema_hash) ||
        !ReadPod(body, cursor, chunk.stride) || !ReadPod(body, cursor, field_count)) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Truncated component chunk header"});
    }
    if (field_count > kMaxFieldCount) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Component chunk field count exceeds limit"});
    }

    chunk.fields.reserve(field_count);
    std::unordered_set<std::string> seen_field_names;
    std::unordered_set<u64> seen_field_hashes;
    std::vector<std::pair<u64, u64>> occupied_ranges;
    seen_field_names.reserve(field_count);
    seen_field_hashes.reserve(field_count);
    occupied_ranges.reserve(field_count);
    for (u32 fi = 0u; fi < field_count; ++fi) {
      ParsedFieldMeta fm{};
      u32 fname_len = 0u;
      if (!ReadPod(body, cursor, fm.name_hash) || !ReadPod(body, cursor, fname_len) ||
          fname_len > body.size() - cursor) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "Truncated component field descriptor"});
      }
      fm.name.assign(reinterpret_cast<const char *>(body.data() + cursor), fname_len);
      cursor += fname_len;
      if (!ReadPod(body, cursor, fm.type) || !ReadPod(body, cursor, fm.stored_size) ||
          !ReadPod(body, cursor, fm.offset)) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "Truncated component field metadata"});
      }
      if (!fm.name.empty() && !seen_field_names.insert(fm.name).second) {
        return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                     "Duplicate field name '" + fm.name + "' in component '" +
                                         chunk.stable_name + "'"});
      }
      if (!seen_field_hashes.insert(fm.name_hash).second) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument,
                  "Duplicate field name hash in component '" + chunk.stable_name + "'"});
      }
      if (fm.stored_size > 0u) {
        const u64 start = fm.offset;
        const u64 end = start + fm.stored_size;
        if (end > chunk.stride) {
          return std::unexpected(
              Error{ErrorCategory::InvalidArgument,
                    "Field offset/size exceeds stride in component '" + chunk.stable_name + "'"});
        }
        for (const auto &[s, e] : occupied_ranges) {
          if (start < e && s < end) {
            return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                         "Overlapping or duplicate field offset in component '" +
                                             chunk.stable_name + "'"});
          }
        }
        occupied_ranges.emplace_back(start, end);
      }
      chunk.fields.push_back(std::move(fm));
    }

    if (!ReadPod(body, cursor, chunk.strtbl_size) || chunk.strtbl_size > body.size() - cursor) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Truncated component string table"});
    }
    chunk.strtbl = reinterpret_cast<const char *>(body.data() + cursor);
    cursor += chunk.strtbl_size;

    if (!ReadPod(body, cursor, chunk.record_count)) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Truncated component record count"});
    }
    const u64 owners_bytes = static_cast<u64>(chunk.record_count) * sizeof(u32);
    if (owners_bytes > body.size() - cursor) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Truncated component owner slots"});
    }
    chunk.owner_slots_raw = body.data() + cursor;
    cursor += static_cast<std::size_t>(owners_bytes);

    /* Verify every owner slot index is in [0, hdr.entity_count). */
    for (u32 r = 0u; r < chunk.record_count; ++r) {
      u32 slot = kInvalidSlot;
      std::memcpy(&slot, chunk.owner_slots_raw + static_cast<std::size_t>(r) * sizeof(u32),
                  sizeof(u32));
      if (slot >= hdr.entity_count) {
        return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                     "Component record owner slot exceeds entity count"});
      }
    }

    if (chunk.stride > 0u && chunk.record_count > (body.size() - cursor) / chunk.stride) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Truncated component record payload"});
    }
    chunk.records = body.data() + cursor;
    cursor += static_cast<std::size_t>(chunk.record_count) * chunk.stride;

    if (!ReadPod(body, cursor, chunk.varblob_size) || chunk.varblob_size > body.size() - cursor) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Truncated component variable blob"});
    }
    chunk.varblob = chunk.varblob_size > 0u ? (body.data() + cursor) : nullptr;
    cursor += chunk.varblob_size;

    /* Reject unsupported future component schema versions before mutating world. */
    if (const ComponentTypeDesc *desc = registry.Find(chunk.stable_name)) {
      if (chunk.schema_version > desc->schema_version) {
        return std::unexpected(Error{ErrorCategory::UnsupportedFormat,
                                     "Unsupported future schema version v" +
                                         std::to_string(chunk.schema_version) + " for component '" +
                                         chunk.stable_name + "'"});
      }
    }

    chunks.push_back(std::move(chunk));
  }

  std::vector<ParsedRelationChunk> relation_chunks;
  if (hdr.format_version >= kWorldBlobVersion) {
    u32 relation_chunk_count = 0u;
    if (!ReadPod(body, cursor, relation_chunk_count)) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Truncated relation chunk count"});
    }
    if (relation_chunk_count > kMaxChunkCount) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "Relation chunk count exceeds limit"});
    }
    relation_chunks.reserve(relation_chunk_count);
    for (u32 ri = 0u; ri < relation_chunk_count; ++ri) {
      ParsedRelationChunk rchunk{};
      u32 rname_len = 0u;
      if (!ReadPod(body, cursor, rname_len) || rname_len == 0u ||
          rname_len > body.size() - cursor) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "Truncated relation chunk name"});
      }
      rchunk.stable_name.assign(reinterpret_cast<const char *>(body.data() + cursor), rname_len);
      cursor += rname_len;

      if (!ReadPod(body, cursor, rchunk.edge_count)) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "Truncated relation edge count"});
      }
      if (rchunk.edge_count > kMaxRelationEdges) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "Relation edge count exceeds limit"});
      }
      const u64 edges_bytes = static_cast<u64>(rchunk.edge_count) * sizeof(RelationEdgeSlot);
      if (edges_bytes > body.size() - cursor) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "Truncated relation edge payload"});
      }
      rchunk.edges_raw = body.data() + cursor;
      cursor += static_cast<std::size_t>(edges_bytes);

      for (u32 ei = 0u; ei < rchunk.edge_count; ++ei) {
        RelationEdgeSlot edge{};
        std::memcpy(&edge, rchunk.edges_raw + static_cast<std::size_t>(ei) * sizeof(edge),
                    sizeof(edge));
        if (edge.source_slot >= hdr.entity_count || edge.target_slot >= hdr.entity_count) {
          return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                       "Relation edge entity slot exceeds entity count"});
        }
      }
      relation_chunks.push_back(std::move(rchunk));
    }
  }

  if (cursor != body.size()) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "Trailing bytes in world blob"});
  }

  /* Pass 2: Spawn fresh entities and decode all registered component chunks. */
  std::vector<ecs::Entity> slot_to_entity;
  slot_to_entity.reserve(hdr.entity_count);
  for (u32 i = 0u; i < hdr.entity_count; ++i) {
    slot_to_entity.push_back(world.Create());
  }
  /* A world with free indices hands them out in any order; slots follow index order so that
     saving the loaded world numbers them the same way. */
  std::ranges::sort(slot_to_entity, {}, &ecs::Entity::index);

  const LoadRemapContext remap_ctx{.slot_to_entity = &slot_to_entity};
  const ecs::codec::CodecEntityRemap codec_remap{
      .to_slot = nullptr,
      .to_entity = &LoadSlotToEntity,
      .user = &remap_ctx,
  };

  WorldLoadSummary summary{};
  summary.entity_count = hdr.entity_count;
  DecodedByteBudget decoded_budget{
      .used = 0u,
      .limit =
          std::min<u64>(512u * 1024u * 1024u, std::max<u64>(1u * 1024u * 1024u, blob.size() * 8u)),
  };
  std::unordered_set<const ComponentFieldDesc *> warned_enums;

  for (const ParsedComponentChunk &chunk : chunks) {
    const ComponentTypeDesc *desc = registry.Find(chunk.stable_name);
    if (!desc || !desc->add) {
      ++summary.component_types_skipped;
      continue;
    }

    const bool needs_migration =
        chunk.schema_version != desc->schema_version && chunk.schema_version < desc->schema_version;
    SchemaMigratorRegistry::MigrationPlan migration_plan;
    if (needs_migration && chunk.record_count > 0u) {
      Result<SchemaMigratorRegistry::MigrationPlan> resolved =
          registry.Migrators().ResolveMigrationPath(chunk.stable_name, chunk.schema_version,
                                                    desc->schema_version);
      if (!resolved) {
        RollbackEntities(world, slot_to_entity);
        return std::unexpected(std::move(resolved.error()));
      }
      migration_plan = std::move(*resolved);
    }

    for (u32 r = 0u; r < chunk.record_count; ++r) {
      u32 owner_slot = kInvalidSlot;
      std::memcpy(&owner_slot, chunk.owner_slots_raw + static_cast<std::size_t>(r) * sizeof(u32),
                  sizeof(u32));
      const ecs::Entity owner = slot_to_entity[owner_slot];
      auto *obj = static_cast<u8 *>(desc->add(world, owner));
      if (!obj)
        continue;

      const u8 *rec = chunk.records + static_cast<std::size_t>(r) * chunk.stride;

      if (needs_migration) {
        nlohmann::json decoded_obj;
        if (!DecodeRecordToJson(chunk, rec, decoded_budget, decoded_obj)) {
          RollbackEntities(world, slot_to_entity);
          return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                       "World blob decoded heap budget exceeded during migration"});
        }
        JsonValue rec_json = mosaic::detail::JsonAccess::Adopt(std::move(decoded_obj));
        for (const ComponentMigratorFn &step_fn : migration_plan) {
          VoidResult step = step_fn(rec_json);
          if (!step) {
            RollbackEntities(world, slot_to_entity);
            return std::unexpected(std::move(step.error()));
          }
        }
        summary.migrations_applied += static_cast<u32>(migration_plan.size());
        if (!ApplyJsonToComponent(*desc, obj, mosaic::detail::JsonAccess::Raw(rec_json), remap_ctx,
                                  codec_remap, decoded_budget)) {
          RollbackEntities(world, slot_to_entity);
          return std::unexpected(
              Error{ErrorCategory::InvalidArgument,
                    "Component '" + chunk.stable_name + "' has invalid data after its migration"});
        }
        ++summary.component_records_loaded;
        continue;
      }

      for (const ParsedFieldMeta &bf : chunk.fields) {
        if (static_cast<u64>(bf.offset) + bf.stored_size > chunk.stride)
          continue;

        const ComponentFieldDesc *f = desc->FindField(bf.name_hash);
        if (!f)
          continue;

        const u8 *src = rec + bf.offset;
        /* An enum that got its REFLECT_ENUM after the blob was written: the blob has its value. */
        if (f->type == ComponentFieldType::Enum &&
            bf.type == static_cast<u8>(ComponentFieldType::Blob) && bf.stored_size == f->size) {
          std::memcpy(obj + f->offset, src, f->size);
          if (!f->enum_hash || f->enum_hash(obj + f->offset) == 0u) {
            RollbackEntities(world, slot_to_entity);
            return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                         "Unknown value in enum field '" + chunk.stable_name + "." +
                                             f->name + "' of world blob"});
          }
          continue;
        }
        if (static_cast<u8>(f->type) != bf.type)
          continue;

        switch (f->type) {
        case ComponentFieldType::String:
        case ComponentFieldType::Path: {
          if (bf.stored_size < 4u)
            break;
          u32 off = 0u;
          std::memcpy(&off, src, 4u);
          std::string decoded;
          if (!ReadInternedString(chunk.strtbl, chunk.strtbl_size, off, decoded_budget, decoded)) {
            RollbackEntities(world, slot_to_entity);
            return std::unexpected(
                Error{ErrorCategory::InvalidArgument, "World blob decoded heap budget exceeded"});
          }
          *reinterpret_cast<std::string *>(obj + f->offset) = std::move(decoded);
          break;
        }
        case ComponentFieldType::EntityRef: {
          if (bf.stored_size < 8u)
            break;
          u32 target_slot = kInvalidSlot;
          std::memcpy(&target_slot, src, 4u);
          *reinterpret_cast<ecs::Entity *>(obj + f->offset) =
              LoadSlotToEntity(&remap_ctx, target_slot);
          break;
        }
        case ComponentFieldType::Enum: {
          if (bf.stored_size == 8u && f->enum_from_hash) {
            u64 hash = 0u;
            std::memcpy(&hash, src, 8u);
            f->enum_from_hash(obj + f->offset, hash);
            if (f->enum_hash && f->enum_hash(obj + f->offset) != hash &&
                warned_enums.insert(f).second)
              LOG_WARN(
                  LogSerialize,
                  "Enum field '{}.{}' has a saved value without a name here; using the default",
                  chunk.stable_name, f->name);
          }
          break;
        }
        case ComponentFieldType::Bool: {
          if (bf.stored_size != 1u || f->size != 1u)
            break;
          if (*src > 1u) {
            RollbackEntities(world, slot_to_entity);
            return std::unexpected(
                Error{ErrorCategory::InvalidArgument, "Invalid bool field in world blob"});
          }
          std::memcpy(obj + f->offset, src, 1u);
          break;
        }
        case ComponentFieldType::F32:
        case ComponentFieldType::F64:
        case ComponentFieldType::Vec2:
        case ComponentFieldType::Vec3:
        case ComponentFieldType::Vec4:
        case ComponentFieldType::Quat: {
          if (bf.stored_size != f->size)
            break;
          if (!IsValidNumber(f->type, src, f->size)) {
            RollbackEntities(world, slot_to_entity);
            return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                         "Non-finite or invalid numeric field in world blob"});
          }
          std::memcpy(obj + f->offset, src, f->size);
          break;
        }
        case ComponentFieldType::Array: {
          if (bf.stored_size < 4u || !f->array_read || !chunk.varblob) {
            RollbackEntities(world, slot_to_entity);
            return std::unexpected(
                Error{ErrorCategory::InvalidArgument, "Invalid array field descriptor"});
          }
          u32 var_off = 0u;
          std::memcpy(&var_off, src, 4u);
          if (var_off > chunk.varblob_size || 4u > chunk.varblob_size - var_off) {
            RollbackEntities(world, slot_to_entity);
            return std::unexpected(
                Error{ErrorCategory::InvalidArgument, "Array field offset out of bounds"});
          }
          u32 len = 0u;
          std::memcpy(&len, chunk.varblob + var_off, 4u);
          if (len > chunk.varblob_size - var_off - 4u) {
            RollbackEntities(world, slot_to_entity);
            return std::unexpected(
                Error{ErrorCategory::InvalidArgument, "Array field length out of bounds"});
          }
          if (!decoded_budget.Charge(len)) {
            RollbackEntities(world, slot_to_entity);
            return std::unexpected(
                Error{ErrorCategory::InvalidArgument, "World blob decoded heap budget exceeded"});
          }
          if (!f->array_read(obj + f->offset, chunk.varblob + var_off + 4u, len, &codec_remap)) {
            RollbackEntities(world, slot_to_entity);
            return std::unexpected(
                Error{ErrorCategory::InvalidArgument, "Corrupt array field in world blob"});
          }
          break;
        }
        default:
          if (bf.stored_size != f->size)
            break;
          std::memcpy(obj + f->offset, src, f->size);
          if (desc->type_id == ecs::ComponentIdFor<ecs::NameComponent>() && f->name == "name" &&
              f->size > 0u) {
            (obj + f->offset)[f->size - 1u] = 0u;
          }
          break;
        }
      }
      ++summary.component_records_loaded;
    }

    ++summary.component_types_loaded;
  }

  /* Restore registered entity relations with remapped entity handles. ChildOf
     edges are held back for RestoreHierarchy. */
  std::vector<ecs::Entity> child_of(slot_to_entity.size());
  for (const ParsedRelationChunk &rchunk : relation_chunks) {
    const RelationTypeDesc *rel = registry.FindRelation(rchunk.stable_name);
    if (!rel || rel->relation_id == ecs::kInvalidRelationId) {
      ++summary.relation_types_skipped;
      continue;
    }
    for (u32 ei = 0u; ei < rchunk.edge_count; ++ei) {
      RelationEdgeSlot edge{};
      std::memcpy(&edge, rchunk.edges_raw + static_cast<std::size_t>(ei) * sizeof(edge),
                  sizeof(edge));
      const ecs::Entity target = slot_to_entity[edge.target_slot];
      if (rel->relation_id != ecs::RelationIdFor<ecs::ChildOf>()) {
        world.AddRelationById(rel->relation_id, slot_to_entity[edge.source_slot], target);
      } else if (ecs::Entity &parent = child_of[edge.source_slot]; !parent.IsValid()) {
        parent = target;
      } else if (parent != target) {
        RollbackEntities(world, slot_to_entity);
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "Entity has two parents in world blob"});
      }
      ++summary.relation_edges_loaded;
    }
    ++summary.relation_types_loaded;
  }

  /* Pass 3: Post-load invariants - ensure TransformComponent entities carry
     WorldTransformComponent and dirty=true, then reconcile the hierarchy. */
  for (const ecs::Entity e : slot_to_entity) {
    if (auto *tr = world.TryGet<ecs::TransformComponent>(e)) {
      if (!IsFiniteMat4(tr->local_matrix)) {
        RollbackEntities(world, slot_to_entity);
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "Non-finite local_matrix in TransformComponent"});
      }
      tr->dirty = true;
      if (!world.Has<ecs::WorldTransformComponent>(e)) {
        (void)world.Add<ecs::WorldTransformComponent>(e);
      }
    }
    if (const auto *wt = world.TryGetConst<ecs::WorldTransformComponent>(e)) {
      if (!IsFiniteMat4(wt->local) || !IsFiniteMat4(wt->world)) {
        RollbackEntities(world, slot_to_entity);
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument, "Non-finite matrix in WorldTransformComponent"});
      }
    }
  }
  if (VoidResult restored = RestoreHierarchy(world, slot_to_entity, child_of); !restored) {
    RollbackEntities(world, slot_to_entity);
    return std::unexpected(std::move(restored.error()));
  }

  if (!slot_to_entity.empty()) {
    world::EnsureHierarchyHooks(world);
    world.Hierarchy().NotifyDirty();
  }

  return summary;
}

} /* namespace mosaic::serialize */
