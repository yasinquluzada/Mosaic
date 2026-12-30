#include <doctest.h>

#include <string>
#include <vector>

#include <mosaic/base/defines.hpp>
#include <mosaic/base/reflect.hpp> /* REFLECT_COMPONENT */
#include <mosaic/ecs/reflect_codec.hpp>
#include <mosaic/math/math.hpp>

namespace codec = mosaic::ecs::codec;

/* A struct that mixes a string, a scalar, a vec3 (POD blob), and a
 * vector-of-POD. */
struct Item {
  std::string name;
  i32 qty = 0;
  glm::vec3 tint{0.0f};
  std::vector<u32> tags;
};
REFLECT_COMPONENT(::Item, name, qty, tint, tags)

/* A component carrying a list of nested structs. */
struct Inventory {
  std::string owner;
  std::vector<Item> items;
  f32 gold = 0.0f;
};
REFLECT_COMPONENT(::Inventory, owner, items, gold)

/* Same field NAMES as Inventory but reordered, with `items` dropped and a new
 * field. */
struct InventoryV2 {
  f32 gold = -1.0f;
  std::string owner;
  i32 brand_new = 42;
};
REFLECT_COMPONENT(::InventoryV2, gold, owner, brand_new)

TEST_CASE("codec round-trips a component with vector<struct>") {
  Inventory inv;
  inv.owner = "hero";
  inv.gold = 12.5f;
  inv.items.push_back({"sword", 1, glm::vec3(1.0f, 0.0f, 0.0f), {10u, 20u}});
  inv.items.push_back({"potion", 5, glm::vec3(0.0f, 1.0f, 0.0f), {}});

  std::vector<u8> buf;
  codec::WriteStruct(buf, inv);

  Inventory out;
  u64 cur = 0;
  REQUIRE(codec::ReadStruct(buf.data(), buf.size(), cur, out));

  CHECK(out.owner == "hero");
  CHECK(out.gold == doctest::Approx(12.5f));
  REQUIRE(out.items.size() == 2);

  CHECK(out.items[0].name == "sword");
  CHECK(out.items[0].qty == 1);
  CHECK(out.items[0].tint.x == doctest::Approx(1.0f));
  REQUIRE(out.items[0].tags.size() == 2);
  CHECK(out.items[0].tags[1] == 20u);

  CHECK(out.items[1].name == "potion");
  CHECK(out.items[1].qty == 5);
  CHECK(out.items[1].tags.empty());
}

TEST_CASE("codec is schema-matched: reorder / missing / new fields degrade "
          "gracefully") {
  Inventory inv;
  inv.owner = "hero";
  inv.gold = 7.0f;
  inv.items.push_back({"x", 1, glm::vec3(0.0f), {}});

  std::vector<u8> buf;
  codec::WriteStruct(buf, inv);

  InventoryV2 out;
  u64 cur = 0;
  REQUIRE(codec::ReadStruct(buf.data(), buf.size(), cur, out));

  CHECK(out.gold == doctest::Approx(7.0f)); /* matched by name despite reorder */
  CHECK(out.owner == "hero");               /* matched                          */
  CHECK(out.brand_new == 42);               /* absent in stream -> default kept  */
}

/* Entity fields nested in structs/vectors - the save/load slot remap path. */
struct Squad {
  std::string label;
  mosaic::ecs::Entity leader;
  std::vector<mosaic::ecs::Entity> members;
};
REFLECT_COMPONENT(::Squad, label, leader, members)

static mosaic::ecs::Entity Ent(u32 index, u32 version) {
  mosaic::ecs::Entity e;
  e.index = index;
  e.version = version;
  return e;
}

TEST_CASE("codec remaps Entity fields through the slot marker") {
  using mosaic::ecs::Entity;

  Squad squad;
  squad.label = "alpha";
  squad.leader = Ent(5, 2);
  squad.members = {Ent(7, 1), Entity{}, Ent(9, 3)};

  /* Save side: entity -> slot = index * 10 (a stand-in for the save-slot map).
   */
  codec::CodecEntityRemap wremap = {};
  wremap.to_slot = [](const void *, Entity e) -> u32 {
    return e.IsValid() ? e.index * 10u : U32_MAX;
  };
  std::vector<u8> buf;
  codec::WriteStruct(buf, squad, &wremap);

  /* Load side: slot -> a fresh entity with a different version. */
  codec::CodecEntityRemap rremap = {};
  rremap.to_entity = [](const void *, u32 slot) -> Entity {
    if (slot == U32_MAX)
      return mosaic::ecs::InvalidEntity;
    return Ent(slot / 10u + 100u, 7u);
  };
  Squad out;
  u64 cur = 0;
  REQUIRE(codec::ReadStruct(buf.data(), buf.size(), cur, out, &rremap));

  CHECK(out.label == "alpha");
  CHECK(out.leader == Ent(105, 7));
  REQUIRE(out.members.size() == 3);
  CHECK(out.members[0] == Ent(107, 7));
  CHECK(out.members[1] == mosaic::ecs::InvalidEntity); /* invalid stays invalid */
  CHECK(out.members[2] == Ent(109, 7));
}

TEST_CASE("codec preserves raw Entity values without remap and rejects them under active remap") {
  using mosaic::ecs::Entity;

  Squad squad;
  squad.leader = Ent(5, 2);
  squad.members = {Ent(7, 1)};

  /* Written without a remap (hot-reload blob path): raw {index, version}. */
  std::vector<u8> buf;
  codec::WriteStruct(buf, squad);

  /* Reading without a remap preserves raw {index, version} handles. */
  {
    Squad out;
    u64 cur = 0;
    REQUIRE(codec::ReadStruct(buf.data(), buf.size(), cur, out, nullptr));
    CHECK(out.leader == Ent(5, 2));
    REQUIRE(out.members.size() == 1);
    CHECK(out.members[0] == Ent(7, 1));
  }

  /* Reading WITH a remap active must reject unremapped raw {index, version} handles. */
  {
    codec::CodecEntityRemap rremap = {};
    rremap.to_entity = [](const void *, u32) -> Entity { return Ent(999, 9); };
    Squad out;
    u64 cur = 0;
    CHECK_FALSE(codec::ReadStruct(buf.data(), buf.size(), cur, out, &rremap));
  }
}

TEST_CASE("codec rejects a truncated buffer") {
  Inventory inv;
  inv.owner = "hero";
  inv.items.push_back({"x", 1, glm::vec3(0.0f), {1u, 2u, 3u}});

  std::vector<u8> buf;
  codec::WriteStruct(buf, inv);

  Inventory out;
  u64 cur = 0;
  CHECK_FALSE(codec::ReadStruct(buf.data(), 8, cur, out)); /* mid-header cut */
}

TEST_CASE("codec rejects vector reserve bomb exceeding remaining payload") {
  /* Wire format for std::vector<u64>: [u32 count][elements...].
   * Claiming 1,000,000 elements in a 16-byte buffer must fail before reserve(). */
  std::vector<u8> bomb(16u, 0u);
  const u32 huge_count = 1'000'000u;
  std::memcpy(bomb.data(), &huge_count, 4u);

  std::vector<u64> out;
  u64 cur = 0u;
  CHECK_FALSE(codec::ReadValue(bomb.data(), bomb.size(), cur, out));
  CHECK(out.empty());
}

TEST_CASE("codec rejects payloads exceeding recursion depth cap") {
  /* Passing depth > kMaxDepth directly tests the recursion guard without
   * triggering exponential compiler template nesting. */
  std::vector<u8> buf;
  codec::PutU32(buf, 1u);
  buf.push_back(0x42u);

  std::vector<u8> out;
  u64 cur = 0u;
  CHECK_FALSE(codec::ReadValue(buf.data(), buf.size(), cur, out, nullptr, codec::kMaxDepth));
  CHECK(out.empty());

  Inventory inv;
  cur = 0u;
  CHECK_FALSE(codec::ReadStruct(buf.data(), buf.size(), cur, inv, nullptr, codec::kMaxDepth));
}

TEST_CASE("codec rejects forged raw Entity handles when remap->to_entity is active") {
  const auto remap_fn = [](const void *, u32 slot) -> mosaic::ecs::Entity {
    return slot == 0u ? mosaic::ecs::Entity{42u, 3u} : mosaic::ecs::InvalidEntity;
  };
  const codec::CodecEntityRemap remap{
      .to_slot = nullptr,
      .to_entity = remap_fn,
      .user = nullptr,
  };

  /* Valid remapped slot (version == kCodecSlotVersion) succeeds. */
  {
    std::vector<u8> buf;
    codec::PutU32(buf, 0u);
    codec::PutU32(buf, codec::kCodecSlotVersion);
    mosaic::ecs::Entity out{};
    u64 cur = 0u;
    REQUIRE(codec::ReadValue(buf.data(), buf.size(), cur, out, &remap));
    CHECK(out == mosaic::ecs::Entity{42u, 3u});
  }

  /* Exact InvalidEntity {U32_MAX, 0} succeeds and decodes to InvalidEntity. */
  {
    std::vector<u8> buf;
    codec::PutU32(buf, mosaic::ecs::InvalidEntity.index);
    codec::PutU32(buf, mosaic::ecs::InvalidEntity.version);
    mosaic::ecs::Entity out{9u, 9u};
    u64 cur = 0u;
    REQUIRE(codec::ReadValue(buf.data(), buf.size(), cur, out, &remap));
    CHECK(out == mosaic::ecs::InvalidEntity);
  }

  /* Forged raw {index, version} handle with non-slot version must be rejected. */
  {
    std::vector<u8> buf;
    codec::PutU32(buf, 7u);
    codec::PutU32(buf, 1u);
    mosaic::ecs::Entity out{};
    u64 cur = 0u;
    CHECK_FALSE(codec::ReadValue(buf.data(), buf.size(), cur, out, &remap));
  }
}
