#pragma once

// Recursive, schema-matched binary codec for REFLECT'd types.
// WriteStruct/ReadStruct walk Reflect<T>::ForEachField and recurse through
// nested structs and std::vector, so a component can carry lists of structs.
// Each struct level stores per-field name-hash + tag
// + length, so reordering/adding/removing fields degrades gracefully at every
// depth.

#include <algorithm>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <mosaic/base/defines.hpp>
#include <mosaic/base/hash.hpp>
#include <mosaic/base/reflect.hpp> // Reflect<T>
#include <mosaic/ecs/ecs.hpp>      // Entity

namespace mosaic::ecs::codec {

/// Field tags as stored in the stream.
enum : u8 { CT_POD = 0, CT_STRING = 1, CT_ENTITY = 2, CT_VECTOR = 3, CT_STRUCT = 4 };

/// Nesting limit when reading.
inline constexpr u32 kMaxDepth = 32u;
inline constexpr u64 kMaxPreReserve = 4096u;
inline constexpr u64 kFieldHeaderBytes = 13u; // 8 hash + 1 tag + 4 len

[[nodiscard]] constexpr u64 CodecHash(std::string_view s) noexcept { return base::Fnv1a64(s); }

template <typename F> constexpr u8 TagOf() noexcept {
  if constexpr (VecElem<F>::is)
    return CT_VECTOR;
  else if constexpr (std::is_same_v<F, std::string>)
    return CT_STRING;
  else if constexpr (std::is_same_v<F, Entity>)
    return CT_ENTITY;
  else if constexpr (kHasReflect<F>)
    return CT_STRUCT;
  else {
    static_assert(std::is_trivially_copyable_v<F>,
                  "reflect codec: field must be std::string, Entity, a REFLECT'd "
                  "struct, std::vector of those, or trivially copyable");
    return CT_POD;
  }
}

template <typename E> consteval u64 MinWireElemSize() noexcept {
  if constexpr (VecElem<E>::is) {
    return 4u; // u32 element count
  } else if constexpr (std::is_same_v<E, std::string>) {
    return 4u; // u32 byte length
  } else if constexpr (std::is_same_v<E, Entity>) {
    return 8u; // u32 index + u32 version
  } else if constexpr (kHasReflect<E>) {
    return 2u; // u16 field_count
  } else {
    return sizeof(E) > 0u ? sizeof(E) : 1u;
  }
}

inline void PutU16(std::vector<u8> &b, u16 x) {
  b.insert(b.end(), reinterpret_cast<u8 *>(&x), reinterpret_cast<u8 *>(&x) + 2);
}
inline void PutU32(std::vector<u8> &b, u32 x) {
  b.insert(b.end(), reinterpret_cast<u8 *>(&x), reinterpret_cast<u8 *>(&x) + 4);
}
inline void PutU64(std::vector<u8> &b, u64 x) {
  b.insert(b.end(), reinterpret_cast<u8 *>(&x), reinterpret_cast<u8 *>(&x) + 8);
}
inline void PutBytes(std::vector<u8> &b, const void *p, u64 n) {
  const u8 *s = static_cast<const u8 *>(p);
  b.insert(b.end(), s, s + n);
}

/// Optional Entity translation. Without it entities are stored as raw {index, version}, which is
/// only valid within one session (hot-reload state). With it they are stored as {save slot,
/// kCodecSlotVersion}, so nested Entity fields survive a save and load.
struct CodecEntityRemap {
  u32 (*to_slot)(const void *user, Entity e) = nullptr;
  Entity (*to_entity)(const void *user, u32 slot) = nullptr;
  const void *user = nullptr;
};
inline constexpr u32 kCodecSlotVersion = 0xFFFFFFFFu;

template <typename T>
void WriteStruct(std::vector<u8> &buf, const T &v, const CodecEntityRemap *remap = nullptr);
template <typename T>
bool ReadStruct(const u8 *d, u64 n, u64 &cur, T &out, const CodecEntityRemap *remap = nullptr,
                u32 depth = 0u);

/// Appends one value's payload, without tag or length.
template <typename F>
void WriteValue(std::vector<u8> &buf, const F &v, const CodecEntityRemap *remap = nullptr) {
  if constexpr (VecElem<F>::is) {
    using E = typename VecElem<F>::type;
    PutU32(buf, static_cast<u32>(v.size()));
    for (const E &e : v)
      WriteValue<E>(buf, e, remap);
  } else if constexpr (std::is_same_v<F, std::string>) {
    PutU32(buf, static_cast<u32>(v.size()));
    PutBytes(buf, v.data(), v.size());
  } else if constexpr (std::is_same_v<F, Entity>) {
    if (remap && remap->to_slot) {
      PutU32(buf, remap->to_slot(remap->user, v));
      PutU32(buf, kCodecSlotVersion);
    } else {
      PutU32(buf, v.index);
      PutU32(buf, v.version);
    }
  } else if constexpr (kHasReflect<F>) {
    WriteStruct(buf, v, remap);
  } else {
    PutBytes(buf, &v, sizeof(F));
  }
}

/// Reads one value from d[cur, n) and advances `cur`. Returns false on truncated, oversized or too
/// deeply nested input; `out` may then be partly written.
template <typename F>
bool ReadValue(const u8 *d, u64 n, u64 &cur, F &out, const CodecEntityRemap *remap = nullptr,
               u32 depth = 0u) {
  if (depth >= kMaxDepth || cur > n)
    return false;
  if constexpr (VecElem<F>::is) {
    using E = typename VecElem<F>::type;
    if (4u > n - cur)
      return false;
    u32 count = 0;
    std::memcpy(&count, d + cur, 4);
    cur += 4;
    constexpr u64 kMinElem = MinWireElemSize<E>();
    if (static_cast<u64>(count) > (n - cur) / kMinElem)
      return false;
    out.clear();
    out.reserve(std::min<u64>(count, kMaxPreReserve));
    for (u32 i = 0; i < count; ++i) {
      E e{};
      if (!ReadValue<E>(d, n, cur, e, remap, depth + 1u))
        return false;
      out.push_back(std::move(e));
    }
    return true;
  } else if constexpr (std::is_same_v<F, std::string>) {
    if (4u > n - cur)
      return false;
    u32 len = 0;
    std::memcpy(&len, d + cur, 4);
    cur += 4;
    if (static_cast<u64>(len) > n - cur)
      return false;
    out.assign(reinterpret_cast<const char *>(d + cur), len);
    cur += len;
    return true;
  } else if constexpr (std::is_same_v<F, bool>) {
    if (cur >= n || d[cur] > 1u)
      return false;
    out = d[cur++] != 0u;
    return true;
  } else if constexpr (std::is_same_v<F, Entity>) {
    if (8u > n - cur)
      return false;
    u32 index = 0, version = 0;
    std::memcpy(&index, d + cur, 4);
    cur += 4;
    std::memcpy(&version, d + cur, 4);
    cur += 4;
    if (remap && remap->to_entity) {
      if (version == kCodecSlotVersion) {
        out = remap->to_entity(remap->user, index);
        return true;
      }
      if (index == InvalidEntity.index && version == InvalidEntity.version) {
        out = InvalidEntity;
        return true;
      }
      return false;
    }
    out.index = index;
    out.version = version;
    return true;
  } else if constexpr (kHasReflect<F>) {
    return ReadStruct(d, n, cur, out, remap, depth + 1u);
  } else {
    if (sizeof(F) > n - cur)
      return false;
    std::memcpy(&out, d + cur, sizeof(F));
    cur += sizeof(F);
    return true;
  }
}

/// [u16 field_count] then per field [u64 name_hash][u8 tag][u32 len][payload], in host byte order.
template <typename T>
void WriteStruct(std::vector<u8> &buf, const T &v, const CodecEntityRemap *remap) {
  u16 field_count = 0;
  Reflect<T>::ForEachField(v, [&](const char *, const auto &, FieldHint) { ++field_count; });
  PutU16(buf, field_count);
  Reflect<T>::ForEachField(v, [&](const char *name, const auto &ref, FieldHint) {
    using F = std::remove_cvref_t<decltype(ref)>;
    PutU64(buf, CodecHash(name));
    buf.push_back(TagOf<F>());
    const u64 len_pos = buf.size();
    PutU32(buf, 0u);
    const u64 start = buf.size();
    WriteValue<F>(buf, ref, remap);
    const u32 len = static_cast<u32>(buf.size() - start);
    std::memcpy(buf.data() + len_pos, &len, 4);
  });
}

/// Matches fields by name hash and tag, so added, removed or reordered fields are tolerated:
/// unknown ones are skipped and missing ones keep their value. Returns false on malformed input,
/// including a POD field whose size changed.
template <typename T>
bool ReadStruct(const u8 *d, u64 n, u64 &cur, T &out, const CodecEntityRemap *remap, u32 depth) {
  if (depth >= kMaxDepth || cur > n)
    return false;
  if (2u > n - cur)
    return false;
  u16 field_count = 0;
  std::memcpy(&field_count, d + cur, 2);
  cur += 2;
  if (static_cast<u64>(field_count) > (n - cur) / kFieldHeaderBytes)
    return false;

  struct Enc {
    u64 hash;
    u8 tag;
    u32 len;
    u64 off;
  };
  std::vector<Enc> encoded;
  encoded.reserve(std::min<u64>(field_count, kMaxPreReserve));
  for (u16 i = 0; i < field_count; ++i) {
    if (kFieldHeaderBytes > n - cur)
      return false;
    Enc e{};
    std::memcpy(&e.hash, d + cur, 8);
    cur += 8;
    e.tag = d[cur];
    cur += 1;
    std::memcpy(&e.len, d + cur, 4);
    cur += 4;
    e.off = cur;
    if (static_cast<u64>(e.len) > n - cur)
      return false;
    cur += e.len;
    encoded.push_back(e);
  }

  bool ok = true;
  Reflect<T>::ForEachField(out, [&](const char *name, auto &ref, FieldHint) {
    if (!ok)
      return;
    using F = std::remove_reference_t<decltype(ref)>;
    const u64 h = CodecHash(name);
    for (const Enc &e : encoded) {
      if (e.hash != h || e.tag != TagOf<F>())
        continue;
      if constexpr (TagOf<F>() == CT_POD) {
        if (e.len != sizeof(F)) {
          ok = false;
          return;
        }
      }
      u64 c = e.off;
      if (!ReadValue<F>(d, e.off + e.len, c, ref, remap, depth + 1u) || c != e.off + e.len) {
        ok = false;
      }
      break;
    }
  });
  return ok;
}

} // namespace mosaic::ecs::codec
