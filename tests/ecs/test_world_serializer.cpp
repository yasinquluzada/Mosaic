#include <doctest.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <mosaic/ai/crowd_agent.hpp>
#include <mosaic/ai/navigation.hpp>
#include <mosaic/animation/components.hpp>
#include <mosaic/audio/components.hpp>
#include <mosaic/base/hash.hpp>
#include <mosaic/core/logging.hpp>
#include <mosaic/ecs/asset_guid.hpp>
#include <mosaic/ecs/components_core.hpp>
#include <mosaic/ecs/reflect_codec.hpp>
#include <mosaic/ecs/relations.hpp>
#include <mosaic/ecs/world.hpp>
#include <mosaic/gfx_2d/components.hpp>
#include <mosaic/gfx_3d/components.hpp>
#include <mosaic/gfx_3d/ecs_render_sync.hpp>
#include <mosaic/physics/components.hpp>
#include <mosaic/scene/prefab.hpp>
#include <mosaic/scene/scene.hpp>
#include <mosaic/serialize/component_metadata.hpp>
#include <mosaic/serialize/world_serializer.hpp>
#include <mosaic/ecs/world_hierarchy.hpp>

namespace {

struct EnemyMarkerTag {};

struct BossMarkerTag {
  static constexpr mosaic::ecs::StorageMode kStorageMode = mosaic::ecs::StorageMode::Sparse;
};

struct TargetingRelation {};
struct OwnsRelation {};

struct CustomBlobPayload {
  u32 flags = 0u;
  u16 tier = 0u;
  u16 kind = 0u;
  f32 weight = 0.0f;

  bool operator==(const CustomBlobPayload &) const noexcept = default;
};

struct SquadMemberEntry {
  mosaic::ecs::Entity member = mosaic::ecs::InvalidEntity;
  f32 priority = 0.0f;
};

struct RichSchemaV1 {
  f32 legacy_score = 0.0f;
  mosaic::assets::AssetGuid mesh_guid{};
  CustomBlobPayload stats{};
  std::vector<SquadMemberEntry> squad;
  std::string label;
};

/* Schema V2: reorders mesh_guid/stats/squad, removes legacy_score, adds
   migrated_rank (populated by migrator) and default_bonus (left default). */
struct RichSchemaV2 {
  i32 migrated_rank = 0;
  std::vector<SquadMemberEntry> squad;
  f32 default_bonus = 7.5f;
  CustomBlobPayload stats{};
  std::string label;
  mosaic::assets::AssetGuid mesh_guid{};
};

struct SwitchState {
  bool on = false;
};

/* The same enum before and after it was given a REFLECT_ENUM. */
enum class LampKindV1 : u8 { Street, Desk, Signal, Retired };
enum class LampKindV2 : u8 { Street, Desk, Signal };

struct LampV1 {
  LampKindV1 kind = LampKindV1::Desk;
};

struct LampV2 {
  LampKindV2 kind = LampKindV2::Desk;
};

/* A later build without Signal. */
enum class LampKindV3 : u8 { Street, Desk };

struct LampV3 {
  LampKindV3 kind = LampKindV3::Desk;
};

/* Counts log lines that contain a text. Write() runs on the logger's thread. */
struct LogCounter final : mosaic::logging::Sink {
  std::string needle;
  std::atomic<int> count{0};

  explicit LogCounter(std::string text) : needle(std::move(text)) {
    mosaic::logging::AddSink(this);
  }
  ~LogCounter() override { mosaic::logging::RemoveSink(this); }
  LogCounter(const LogCounter &) = delete;
  LogCounter &operator=(const LogCounter &) = delete;

  void Write(mosaic::logging::Priority, std::string_view line) override {
    if (line.find(needle) != std::string_view::npos)
      ++count;
  }
  int Count() {
    mosaic::logging::Flush();
    return count;
  }
};

} /* namespace */

REFLECT_BEGIN(SwitchState)
REFLECT_FIELD(on)
REFLECT_END()

REFLECT_ENUM(LampKindV2, Street, Desk, Signal)
REFLECT_ENUM(LampKindV3, Street, Desk)

REFLECT_BEGIN(LampV1)
REFLECT_FIELD(kind)
REFLECT_END()

REFLECT_BEGIN(LampV2)
REFLECT_FIELD(kind)
REFLECT_END()

REFLECT_BEGIN(LampV3)
REFLECT_FIELD(kind)
REFLECT_END()

REFLECT_BEGIN(SquadMemberEntry)
REFLECT_FIELD(member)
REFLECT_FIELD(priority)
REFLECT_END()

REFLECT_BEGIN(RichSchemaV1)
REFLECT_FIELD(legacy_score)
REFLECT_FIELD(mesh_guid)
REFLECT_FIELD(stats)
REFLECT_FIELD(squad)
REFLECT_FIELD(label)
REFLECT_END()

REFLECT_BEGIN(RichSchemaV2)
REFLECT_FIELD(migrated_rank)
REFLECT_FIELD(squad)
REFLECT_FIELD(default_bonus)
REFLECT_FIELD(stats)
REFLECT_FIELD(label)
REFLECT_FIELD(mesh_guid)
REFLECT_END()

TEST_SUITE("WorldSerializer") {

  TEST_CASE("WorldSerializer round-trips tag components and built-in/custom entity relations") {
    mosaic::serialize::TypeRegistry reg;
    REQUIRE(
        reg.Register(mosaic::serialize::DescribeComponent<EnemyMarkerTag>(
                         "test.tag.enemy", "Enemy Tag", "Tests", mosaic::serialize::kCompSnapshot))
            .has_value());
    REQUIRE(
        reg.Register(mosaic::serialize::DescribeComponent<BossMarkerTag>(
                         "test.tag.boss", "Boss Tag", "Tests", mosaic::serialize::kCompSnapshot))
            .has_value());
    REQUIRE(reg.RegisterRelation<TargetingRelation>("test.rel.targeting").has_value());
    REQUIRE(reg.RegisterRelation<OwnsRelation>("test.rel.owns").has_value());

    mosaic::ecs::World src;
    /* Churn entities so source IDs do not align with destination IDs. */
    const auto churn0 = src.Create();
    const auto churn1 = src.Create();
    src.Destroy(churn0);
    src.Destroy(churn1);

    const auto hero = src.Create();
    const auto grunt = src.Create();
    const auto boss = src.Create();
    const auto relic = src.Create();

    src.Add<mosaic::ecs::NameComponent>(hero).Set("Hero");
    src.Add<mosaic::ecs::NameComponent>(grunt).Set("Grunt");
    src.Add<mosaic::ecs::NameComponent>(boss).Set("Boss");
    src.Add<mosaic::ecs::NameComponent>(relic).Set("Relic");

    src.Add<EnemyMarkerTag>(grunt);
    src.Add<EnemyMarkerTag>(boss);
    src.Add<BossMarkerTag>(boss);

    /* Direct ChildOf relation without HierarchyComponent, plus custom relations. */
    src.AddRelation<mosaic::ecs::ChildOf>(relic, boss);
    src.AddRelation<TargetingRelation>(grunt, hero);
    src.AddRelation<TargetingRelation>(boss, hero);
    src.AddRelation<OwnsRelation>(boss, relic);

    std::vector<u8> blob;
    mosaic::serialize::SaveWorldToBlob(src, reg, blob);
    REQUIRE_FALSE(blob.empty());

    mosaic::ecs::World dst;
    const auto res = mosaic::serialize::LoadWorldFromBlob(dst, reg, blob);
    REQUIRE(res.has_value());
    CHECK(res->entity_count == 4u);
    CHECK(res->relation_types_loaded == 3u);
    CHECK(res->relation_edges_loaded == 4u);
    CHECK(res->relation_types_skipped == 0u);

    mosaic::ecs::Entity d_hero;
    mosaic::ecs::Entity d_grunt;
    mosaic::ecs::Entity d_boss;
    mosaic::ecs::Entity d_relic;
    for (auto [e, nc] : dst.View<const mosaic::ecs::NameComponent>()) {
      if (nc.Get() == "Hero")
        d_hero = e;
      else if (nc.Get() == "Grunt")
        d_grunt = e;
      else if (nc.Get() == "Boss")
        d_boss = e;
      else if (nc.Get() == "Relic")
        d_relic = e;
    }
    REQUIRE(dst.IsValid(d_hero));
    REQUIRE(dst.IsValid(d_grunt));
    REQUIRE(dst.IsValid(d_boss));
    REQUIRE(dst.IsValid(d_relic));

    /* Tag components preserved strictly on matching entities. */
    CHECK_FALSE(dst.Has<EnemyMarkerTag>(d_hero));
    CHECK(dst.Has<EnemyMarkerTag>(d_grunt));
    CHECK(dst.Has<EnemyMarkerTag>(d_boss));
    CHECK_FALSE(dst.Has<EnemyMarkerTag>(d_relic));

    CHECK_FALSE(dst.Has<BossMarkerTag>(d_hero));
    CHECK_FALSE(dst.Has<BossMarkerTag>(d_grunt));
    CHECK(dst.Has<BossMarkerTag>(d_boss));
    CHECK_FALSE(dst.Has<BossMarkerTag>(d_relic));

    /* Built-in ChildOf and custom relations restored with remapped handles. */
    CHECK(dst.HasRelation<mosaic::ecs::ChildOf>(d_relic, d_boss));
    REQUIRE(dst.Has<mosaic::ecs::HierarchyComponent>(d_relic));
    CHECK(dst.Get<mosaic::ecs::HierarchyComponent>(d_relic).parent == d_boss);
    CHECK(dst.Get<mosaic::ecs::HierarchyComponent>(d_boss).first_child == d_relic);
    CHECK(dst.HasRelation<TargetingRelation>(d_grunt, d_hero));
    CHECK(dst.HasRelation<TargetingRelation>(d_boss, d_hero));
    CHECK(dst.HasRelation<OwnsRelation>(d_boss, d_relic));
    CHECK_FALSE(dst.HasRelation<OwnsRelation>(d_hero, d_relic));

    /* Unregistered relation chunks are skipped without failing the load. */
    mosaic::serialize::TypeRegistry partial_reg;
    mosaic::ecs::World partial_dst;
    const auto partial_res = mosaic::serialize::LoadWorldFromBlob(partial_dst, partial_reg, blob);
    REQUIRE(partial_res.has_value());
    CHECK(partial_res->relation_types_loaded == 1u); /* built-in ChildOf */
    CHECK(partial_res->relation_types_skipped == 2u);
  }

  TEST_CASE("WorldSerializer schema migration preserves Array, Blob, and AssetRef fields") {
    mosaic::serialize::TypeRegistry v1_reg;
    auto d1 = mosaic::serialize::DescribeComponent<RichSchemaV1>(
        "test.ws.rich_schema", "Rich Schema", "Tests", mosaic::serialize::kCompSnapshot);
    d1.schema_version = 1u;
    REQUIRE(v1_reg.Register(std::move(d1)).has_value());

    mosaic::ecs::World src;
    const auto churn = src.Create();
    src.Destroy(churn);
    const auto leader = src.Create();
    const auto ally_a = src.Create();
    const auto ally_b = src.Create();
    src.Add<mosaic::ecs::NameComponent>(leader).Set("Leader");
    src.Add<mosaic::ecs::NameComponent>(ally_a).Set("AllyA");
    src.Add<mosaic::ecs::NameComponent>(ally_b).Set("AllyB");

    const mosaic::assets::AssetGuid expected_guid{0x0123456789ABCDEFu, 0xFEDCBA9876543210u};
    const CustomBlobPayload expected_blob{
        .flags = 0xDEADBEEFu,
        .tier = 4u,
        .kind = 9u,
        .weight = 12.25f,
    };

    auto &v1 = src.Add<RichSchemaV1>(leader);
    v1.legacy_score = 42.0f;
    v1.mesh_guid = expected_guid;
    v1.stats = expected_blob;
    v1.squad.push_back(SquadMemberEntry{ally_a, 1.5f});
    v1.squad.push_back(SquadMemberEntry{ally_b, 3.0f});
    v1.label = "AlphaSquad";

    std::vector<u8> blob;
    mosaic::serialize::SaveWorldToBlob(src, v1_reg, blob);
    REQUIRE_FALSE(blob.empty());

    mosaic::serialize::TypeRegistry v2_reg;
    auto d2 = mosaic::serialize::DescribeComponent<RichSchemaV2>(
        "test.ws.rich_schema", "Rich Schema", "Tests", mosaic::serialize::kCompSnapshot);
    d2.schema_version = 2u;
    REQUIRE(v2_reg.Register(std::move(d2)).has_value());
    REQUIRE(v2_reg.RegisterMigrator(
        "test.ws.rich_schema", 1u, 2u, [](mosaic::JsonValue &j) -> mosaic::VoidResult {
          const std::optional<mosaic::JsonValue> score = j.Take("legacy_score");
          const f64 legacy = score ? score->View().AsF64().value_or(0.0) : 0.0;
          return j.Set("migrated_rank", mosaic::JsonValue(static_cast<i32>(legacy) * 2));
        }));

    mosaic::ecs::World dst;
    const auto load_res = mosaic::serialize::LoadWorldFromBlob(dst, v2_reg, blob);
    REQUIRE(load_res.has_value());
    CHECK(load_res->entity_count == 3u);
    CHECK(load_res->migrations_applied == 1u);

    mosaic::ecs::Entity d_leader;
    mosaic::ecs::Entity d_ally_a;
    mosaic::ecs::Entity d_ally_b;
    for (auto [e, nc] : dst.View<const mosaic::ecs::NameComponent>()) {
      if (nc.Get() == "Leader")
        d_leader = e;
      else if (nc.Get() == "AllyA")
        d_ally_a = e;
      else if (nc.Get() == "AllyB")
        d_ally_b = e;
    }
    REQUIRE(dst.IsValid(d_leader));
    REQUIRE(dst.IsValid(d_ally_a));
    REQUIRE(dst.IsValid(d_ally_b));
    REQUIRE(dst.Has<RichSchemaV2>(d_leader));

    const auto &v2 = dst.Get<RichSchemaV2>(d_leader);
    CHECK(v2.migrated_rank == 84);
    CHECK(v2.default_bonus == doctest::Approx(7.5f));
    CHECK(v2.label == "AlphaSquad");
    CHECK(v2.mesh_guid == expected_guid);
    CHECK(v2.stats == expected_blob);
    REQUIRE(v2.squad.size() == 2u);
    CHECK(v2.squad[0].member == d_ally_a);
    CHECK(v2.squad[0].priority == doctest::Approx(1.5f));
    CHECK(v2.squad[1].member == d_ally_b);
    CHECK(v2.squad[1].priority == doctest::Approx(3.0f));
  }

  TEST_CASE("Scene SaveWorldState/LoadWorldState round-trips components, tags, and relations") {
    mosaic::ecs::World src;
    const auto e1 = src.Create();
    auto &tr1 = mosaic::ecs::AddTransform(src, e1);
    tr1.position = {4.0f, 5.0f, 6.0f};
    src.Add<mosaic::ecs::NameComponent>(e1).Set("Outpost");

    const auto e2 = src.Create();
    auto &tr2 = mosaic::ecs::AddTransform(src, e2);
    tr2.position = {-2.0f, 1.0f, 8.0f};
    src.Add<mosaic::ecs::NameComponent>(e2).Set("Beacon");
    src.Add<EnemyMarkerTag>(e2);
    src.AddRelation<mosaic::ecs::ChildOf>(e2, e1);

    mosaic::serialize::TypeRegistry reg;
    REQUIRE(reg
                .Register(mosaic::serialize::DescribeComponent<EnemyMarkerTag>(
                    "test.scene.enemy_tag", "Enemy Tag", "Tests", mosaic::serialize::kCompSnapshot))
                .has_value());

    const std::vector<u8> world_blob = mosaic::scene::SaveWorldState(src, reg);
    REQUIRE_FALSE(world_blob.empty());

    mosaic::ecs::World state_dst;
    const auto state_res = mosaic::scene::LoadWorldState(state_dst, reg, world_blob);
    REQUIRE(state_res.has_value());
    CHECK(state_res->entity_count == 2u);
    CHECK(state_res->relation_edges_loaded == 1u);

    mosaic::ecs::Entity d_outpost;
    mosaic::ecs::Entity d_beacon;
    for (auto [e, nc] : state_dst.View<const mosaic::ecs::NameComponent>()) {
      if (nc.Get() == "Outpost")
        d_outpost = e;
      else if (nc.Get() == "Beacon")
        d_beacon = e;
    }
    REQUIRE(state_dst.IsValid(d_outpost));
    REQUIRE(state_dst.IsValid(d_beacon));
    CHECK(state_dst.Has<EnemyMarkerTag>(d_beacon));
    CHECK_FALSE(state_dst.Has<EnemyMarkerTag>(d_outpost));
    CHECK(state_dst.HasRelation<mosaic::ecs::ChildOf>(d_beacon, d_outpost));
    CHECK(state_dst.Get<mosaic::ecs::TransformComponent>(d_outpost).position.x ==
          doctest::Approx(4.0f));
  }

} /* TEST_SUITE("WorldSerializer") */

TEST_CASE("LoadWorldFromBlob rejects cyclic, contradictory and torn hierarchies") {
  using namespace mosaic;
  const serialize::TypeRegistry types;
  const auto rejects = [&types](const ecs::World &src) {
    std::vector<u8> blob;
    serialize::SaveWorldToBlob(src, types, blob);
    ecs::World dst;
    return !serialize::LoadWorldFromBlob(dst, types, blob).has_value() && dst.EntityCount() == 0u;
  };

  {
    ecs::World src;
    const auto a = src.Create();
    const auto b = src.Create();
    src.AddRelation<ecs::ChildOf>(a, b);
    src.AddRelation<ecs::ChildOf>(b, a);
    CHECK(rejects(src));
  }
  {
    ecs::World src;
    const auto a = src.Create();
    const auto b = src.Create();
    src.Add<ecs::HierarchyComponent>(a, ecs::HierarchyComponent{.parent = b, .first_child = b});
    src.Add<ecs::HierarchyComponent>(b, ecs::HierarchyComponent{.parent = a, .first_child = a});
    CHECK(rejects(src));
  }
  {
    ecs::World src;
    const auto child = src.Create();
    const auto parent = src.Create();
    const auto other = src.Create();
    REQUIRE(world::TrySetParent(src, child, parent));
    src.RemoveRelation<ecs::ChildOf>(child, parent);
    src.AddRelation<ecs::ChildOf>(child, other);
    CHECK(rejects(src));
  }
  {
    ecs::World src;
    const auto child = src.Create();
    const auto parent = src.Create();
    REQUIRE(world::TrySetParent(src, child, parent));
    src.Get<ecs::HierarchyComponent>(parent).first_child = ecs::InvalidEntity;
    CHECK(rejects(src));
  }
}

TEST_CASE("Blobs with a bool byte above 1 are rejected") {
  using namespace mosaic;
  serialize::TypeRegistry types;
  REQUIRE(types.Register<SwitchState>("test.ws.switch", "Switch", "Tests").has_value());
  ecs::World src;
  const auto entity = src.Create();
  src.Add<SwitchState>(entity);
  const u8 corrupt = 2u;
  std::memcpy(&src.Get<SwitchState>(entity).on, &corrupt, 1u);
  std::vector<u8> blob;
  serialize::SaveWorldToBlob(src, types, blob);

  ecs::World dst;
  CHECK_FALSE(serialize::LoadWorldFromBlob(dst, types, blob).has_value());
  CHECK(dst.EntityCount() == 0u);

  bool decoded = false;
  u64 cursor = 0u;
  CHECK_FALSE(ecs::codec::ReadValue(&corrupt, 1u, cursor, decoded));
}

TEST_CASE("Enum values saved before REFLECT_ENUM load, or fail by name, but never turn default") {
  using namespace mosaic;
  serialize::TypeRegistry before;
  serialize::TypeRegistry after;
  REQUIRE(before.Register<LampV1>("test.ws.lamp", "Lamp", "Tests").has_value());
  REQUIRE(after.Register<LampV2>("test.ws.lamp", "Lamp", "Tests").has_value());

  ecs::World src;
  const ecs::Entity lamp = src.Create();
  src.Add<LampV1>(lamp).kind = LampKindV1::Signal;
  std::vector<u8> blob;
  serialize::SaveWorldToBlob(src, before, blob);
  ecs::World dst;
  REQUIRE(serialize::LoadWorldFromBlob(dst, after, blob).has_value());
  REQUIRE(dst.EntityCount() == 1u);
  CHECK(dst.Get<LampV2>(dst.Entities()[0]).kind == LampKindV2::Signal);

  src.Get<LampV1>(lamp).kind = LampKindV1::Retired;
  serialize::SaveWorldToBlob(src, before, blob);
  ecs::World rejected;
  const auto unknown = serialize::LoadWorldFromBlob(rejected, after, blob);
  REQUIRE_FALSE(unknown.has_value());
  CHECK(unknown.error().message.find("test.ws.lamp.kind") != std::string::npos);
  CHECK(rejected.EntityCount() == 0u);

  /* Scene files held the number, which now has to be a name. */
  src.Get<LampV1>(lamp).kind = LampKindV1::Signal;
  const auto scene = scene::SerializeScene(src, std::vector{lamp}, before);
  REQUIRE(scene.has_value());
  const auto numbered = scene::InstantiateSceneFromJsonText(rejected, scene->Dump(), after);
  REQUIRE_FALSE(numbered.has_value());
  CHECK(numbered.error().message.find("test.ws.lamp.kind") != std::string::npos);
  CHECK(rejected.EntityCount() == 0u);
}

TEST_CASE("An enumerator this build no longer has loads as the default with one warning") {
  using namespace mosaic;
  serialize::TypeRegistry before;
  serialize::TypeRegistry after;
  REQUIRE(before.Register<LampV2>("test.ws.lamp", "Lamp", "Tests").has_value());
  REQUIRE(after.Register<LampV3>("test.ws.lamp", "Lamp", "Tests").has_value());

  ecs::World src;
  src.Add<LampV2>(src.Create()).kind = LampKindV2::Signal;
  src.Add<LampV2>(src.Create()).kind = LampKindV2::Signal;
  src.Add<LampV2>(src.Create()).kind = LampKindV2::Street;
  std::vector<u8> blob;
  serialize::SaveWorldToBlob(src, before, blob);

  LogCounter warnings("test.ws.lamp.kind");
  ecs::World dst;
  REQUIRE(serialize::LoadWorldFromBlob(dst, after, blob).has_value());
  std::vector<LampKindV3> kinds;
  for (auto [entity, lamp] : dst.View<const LampV3>())
    kinds.push_back(lamp.kind);
  std::ranges::sort(kinds);
  CHECK(kinds == std::vector{LampKindV3::Street, LampKindV3::Desk, LampKindV3::Desk});
  CHECK(warnings.Count() == 1);
}

TEST_CASE("Scenes and prefabs keep references between their entities") {
  using namespace mosaic;
  serialize::TypeRegistry registry;
  REQUIRE(registry.Register<ecs::JointComponent>("joint", "Joint", "Physics").has_value());
  REQUIRE(registry.RegisterRelation<TargetingRelation>("test.rel.targeting").has_value());
  REQUIRE(registry.RegisterRelation<OwnsRelation>("test.rel.owns").has_value());

  ecs::World src;
  (void)src.Create(); /* so that indices in the document differ from entity indices */
  const ecs::Entity frame = src.Create();
  const ecs::Entity door = src.Create();
  const ecs::Entity handle = src.Create();
  /* A new child goes in front, so the prefab lists the door before the handle. */
  REQUIRE(world::TrySetParent(src, handle, frame));
  REQUIRE(world::TrySetParent(src, door, frame));
  src.Add<ecs::NameComponent>(door).Set("Door");
  /* The first entity refers to a later one, the last to an earlier one. */
  auto &hinge = src.Add<ecs::JointComponent>(frame);
  hinge.type = ecs::JointType::Hinge;
  hinge.connected_entity = door;
  hinge.max_limit = 1.5f;
  src.Add<ecs::JointComponent>(handle).connected_entity = door;
  src.Add<ecs::JointComponent>(door); /* tied to the world */
  src.AddRelation<TargetingRelation>(door, handle);
  src.AddRelation<TargetingRelation>(door, frame);

  const auto check = [](const ecs::World &world, std::span<const ecs::Entity> made) {
    REQUIRE(made.size() == 3u);
    const auto &loaded = world.Get<ecs::JointComponent>(made[0]);
    CHECK(loaded.type == ecs::JointType::Hinge);
    CHECK(loaded.max_limit == 1.5f);
    CHECK(loaded.connected_entity == made[1]);
    CHECK(world.Get<ecs::JointComponent>(made[2]).connected_entity == made[1]);
    CHECK_FALSE(world.Get<ecs::JointComponent>(made[1]).connected_entity.IsValid());
    CHECK(world.HasRelation<TargetingRelation>(made[1], made[0]));
    CHECK(world.HasRelation<TargetingRelation>(made[1], made[2]));
    CHECK(world.Get<ecs::HierarchyComponent>(made[1]).parent == made[0]);
  };

  LogCounter warnings("[Scene]");
  const auto scene = scene::SerializeScene(src, std::vector{frame, door, handle}, registry);
  REQUIRE(scene.has_value());
  CHECK(warnings.Count() == 0);
  ecs::World dst;
  (void)dst.Create();
  const auto loaded = scene::InstantiateScene(dst, scene->View(), registry);
  REQUIRE_MESSAGE(loaded.has_value(), (loaded.has_value() ? "" : loaded.error().message));
  check(dst, loaded->entities);
  /* The same document comes out again. */
  const auto again = scene::SerializeScene(dst, loaded->entities, registry);
  REQUIRE(again.has_value());
  CHECK(again->Dump() == scene->Dump());

  scene::PrefabRegistry prefabs;
  auto prefab = scene::CreatePrefabFromSubtree(src, frame, "door", registry);
  REQUIRE(prefab.has_value());
  REQUIRE(prefabs.RegisterPrefab("door", std::move(prefab->document)).has_value());
  for (int i = 0; i < 2; ++i) {
    const auto placed = scene::InstantiatePrefab(dst, "door", prefabs, registry, {});
    REQUIRE_MESSAGE(placed.has_value(), (placed.has_value() ? "" : placed.error().message));
    check(dst, placed->entities);
  }

  /* An override can point the joint elsewhere, also by name. */
  scene::PrefabInstanceOptions options;
  auto patch = JsonValue::Parse(R"({"connected_entity": 2})");
  REQUIRE(patch.has_value());
  options.overrides.push_back({.component_name = "joint", .patch = *patch});
  const auto patched = scene::InstantiatePrefab(dst, "door", prefabs, registry, options);
  REQUIRE(patched.has_value());
  CHECK(dst.Get<ecs::JointComponent>(patched->entities[0]).connected_entity ==
        patched->entities[2]);
  auto by_name = JsonValue::Parse(R"({"connected_entity": "Door"})");
  REQUIRE(by_name.has_value());
  options.overrides[0].patch = *by_name;
  const auto named = scene::InstantiatePrefab(dst, "door", prefabs, registry, options);
  REQUIRE(named.has_value());
  CHECK(dst.Get<ecs::JointComponent>(named->entities[0]).connected_entity == named->entities[1]);
}

TEST_CASE("Saving a scene reports what it cannot keep") {
  using namespace mosaic;
  serialize::TypeRegistry registry;
  REQUIRE(registry.Register<ecs::JointComponent>("joint", "Joint", "Physics").has_value());
  REQUIRE(registry.Register<RichSchemaV1>("test.ws.rich", "Rich", "Tests").has_value());
  REQUIRE(registry.RegisterRelation<OwnsRelation>("test.rel.owns").has_value());

  ecs::World src;
  const ecs::Entity saved = src.Create();
  const ecs::Entity other = src.Create();
  ecs::AddTransform(src, saved);
  src.Add<ecs::JointComponent>(saved).connected_entity = other;
  src.Add<RichSchemaV1>(saved);
  src.AddRelation<OwnsRelation>(saved, other);
  src.Add<RichSchemaV1>(other);

  LogCounter lost("2 references");
  LogCounter without_json("test.ws.rich' has no JSON form and was not saved, on 1 entities");
  LogCounter warnings("[WARN]");
  const auto scene = scene::SerializeScene(src, std::vector{saved}, registry);
  REQUIRE(scene.has_value());
  CHECK(lost.Count() == 1);
  CHECK(without_json.Count() == 1);
  CHECK(warnings.Count() == 2);

  ecs::World dst;
  const auto loaded = scene::InstantiateScene(dst, scene->View(), registry);
  REQUIRE(loaded.has_value());
  CHECK_FALSE(dst.Get<ecs::JointComponent>(loaded->entities[0]).connected_entity.IsValid());
}

TEST_CASE("Bad references in a scene fail the load and leave no entities") {
  using namespace mosaic;
  serialize::TypeRegistry registry;
  REQUIRE(registry.Register<ecs::JointComponent>("joint", "Joint", "Physics").has_value());
  REQUIRE(registry.RegisterRelation<OwnsRelation>("test.rel.owns").has_value());
  const auto joint = [](const char *target) {
    return std::string(R"({"entities": [{"components": {"joint": {"connected_entity": )") + target +
           "}}}]}";
  };
  const auto relations = [](const char *value) {
    return std::string(R"({"entities": [{"relations": )") + value + "}]}";
  };
  for (const std::string &document :
       {joint("1"), joint("-1"), joint("0.5"), joint("\"Nobody\""), joint("[0]"), relations("[0]"),
        relations(R"({"test.rel.owns": 0})"), relations(R"({"test.rel.owns": [1]})"),
        relations(R"({"test.rel.unknown": [0]})"), relations(R"({"mosaic.core.child_of": [0]})")}) {
    CAPTURE(document);
    ecs::World world;
    CHECK_FALSE(scene::InstantiateSceneFromJsonText(world, document, registry).has_value());
    CHECK(world.EntityCount() == 0u);
  }
  ecs::World world;
  CHECK(scene::InstantiateSceneFromJsonText(world, joint("0"), registry).has_value());
  CHECK(scene::InstantiateSceneFromJsonText(world, joint("null"), registry).has_value());
}

TEST_CASE("Migrating a raw enum value needs a migrator that writes a known name") {
  using namespace mosaic;
  serialize::TypeRegistry before;
  REQUIRE(before.Register<LampV1>("test.ws.lamp", "Lamp", "Tests").has_value());
  ecs::World src;
  src.Add<LampV1>(src.Create()).kind = LampKindV1::Signal;
  std::vector<u8> blob;
  serialize::SaveWorldToBlob(src, before, blob);

  const auto load = [&](serialize::ComponentMigratorFn migrator) {
    serialize::TypeRegistry after;
    auto desc = serialize::DescribeComponent<LampV2>("test.ws.lamp", "Lamp", "Tests",
                                                     serialize::kCompSnapshot);
    desc.schema_version = 2u;
    REQUIRE(after.Register(std::move(desc)).has_value());
    REQUIRE(after.RegisterMigrator("test.ws.lamp", 1u, 2u, std::move(migrator)).has_value());
    ecs::World dst;
    const bool loaded = serialize::LoadWorldFromBlob(dst, after, blob).has_value();
    CHECK(dst.EntityCount() == (loaded ? 1u : 0u));
    return loaded ? std::optional(dst.Get<LampV2>(dst.Entities()[0]).kind) : std::nullopt;
  };
  CHECK(load([](JsonValue &j) { return j.Set("kind", JsonValue("Signal")); }) ==
        LampKindV2::Signal);
  CHECK_FALSE(load([](JsonValue &) { return VoidResult{}; }).has_value());
  CHECK_FALSE(load([](JsonValue &j) { return j.Set("kind", JsonValue("Retired")); }).has_value());
}

TEST_CASE("LoadWorldFromBlob rejects migrated integers that do not fit their field") {
  using namespace mosaic;
  serialize::TypeRegistry v1;
  REQUIRE(v1.Register<RichSchemaV1>("test.ws.narrow", "Narrow", "Tests").has_value());
  ecs::World src;
  src.Add<RichSchemaV1>(src.Create());
  std::vector<u8> blob;
  serialize::SaveWorldToBlob(src, v1, blob);

  serialize::TypeRegistry v2;
  auto desc = serialize::DescribeComponent<RichSchemaV2>("test.ws.narrow", "Narrow", "Tests",
                                                         serialize::kCompSnapshot);
  desc.schema_version = 2u;
  REQUIRE(v2.Register(std::move(desc)).has_value());
  REQUIRE(v2.RegisterMigrator("test.ws.narrow", 1u, 2u, [](JsonValue &j) -> VoidResult {
              return j.Set("migrated_rank", JsonValue(i64{1} << 40));
            }).has_value());

  ecs::World dst;
  CHECK_FALSE(serialize::LoadWorldFromBlob(dst, v2, blob).has_value());
  CHECK(dst.EntityCount() == 0u);
}

TEST_CASE("LoadWorldFromBlob rejects 28-byte 10M-entity allocation bomb") {
  /* 24-byte WorldBlobHeader ("MOSW" v2, entity_count = 10,000,000,
   * component_chunk_count = 0) + 4-byte relation_chunk_count = 0 with a valid
   * FNV-1a payload checksum. */
  std::vector<u8> bomb(28u, 0u);
  const u32 magic = 0x57534F4Du;
  const u32 version = 2u;
  const u32 entity_count = 10'000'000u;
  const u32 chunk_count = 0u;
  const u64 payload_hash = mosaic::base::Fnv1a64Bytes(bomb.data() + 24u, 4u);

  std::memcpy(bomb.data() + 0u, &magic, 4u);
  std::memcpy(bomb.data() + 4u, &version, 4u);
  std::memcpy(bomb.data() + 8u, &entity_count, 4u);
  std::memcpy(bomb.data() + 12u, &chunk_count, 4u);
  std::memcpy(bomb.data() + 16u, &payload_hash, 8u);

  mosaic::ecs::World world;
  const auto reg = mosaic::serialize::TypeRegistry{};
  const auto res = mosaic::serialize::LoadWorldFromBlob(world, reg, bomb);
  CHECK_FALSE(res.has_value());
  CHECK(world.EntityCount() == 0u);
}

namespace {

using mosaic::ecs::Entity;
using mosaic::ecs::World;
using mosaic::serialize::ComponentFieldType;
using mosaic::serialize::ComponentTypeDesc;
using mosaic::serialize::TypeRegistry;

std::vector<u8> Snapshot(const World &world, const TypeRegistry &registry) {
  std::vector<u8> blob;
  mosaic::serialize::SaveWorldToBlob(world, registry, blob);
  return blob;
}

Entity Named(World &world, const char *name) {
  const Entity entity = world.Create();
  world.Add<mosaic::ecs::NameComponent>(entity).Set(name);
  return entity;
}

Entity FindNamed(World &world, const std::string &name) {
  for (auto [entity, component] : world.View<const mosaic::ecs::NameComponent>())
    if (component.Get() == name)
      return entity;
  return mosaic::ecs::InvalidEntity;
}

/* Sets every scalar field to something other than its default. */
void Perturb(const ComponentTypeDesc &desc, u8 *object, Entity other) {
  for (const auto &field : desc.fields) {
    u8 *at = object + field.offset;
    const f32 floats[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    switch (field.type) {
    case ComponentFieldType::F32:
    case ComponentFieldType::Vec2:
    case ComponentFieldType::Vec3:
    case ComponentFieldType::Vec4:
    case ComponentFieldType::Quat:
      std::memcpy(at, floats, field.size);
      break;
    case ComponentFieldType::F64: {
      const f64 value = 2.5;
      std::memcpy(at, &value, sizeof(value));
      break;
    }
    case ComponentFieldType::I8:
    case ComponentFieldType::I16:
    case ComponentFieldType::I32:
    case ComponentFieldType::I64:
    case ComponentFieldType::U8:
    case ComponentFieldType::U16:
    case ComponentFieldType::U32:
    case ComponentFieldType::U64: {
      const u64 value = 3u;
      std::memcpy(at, &value, field.size);
      break;
    }
    case ComponentFieldType::Bool:
      *reinterpret_cast<bool *>(at) = !*reinterpret_cast<bool *>(at);
      break;
    case ComponentFieldType::String:
    case ComponentFieldType::Path:
      *reinterpret_cast<std::string *>(at) = "changed " + field.name;
      break;
    case ComponentFieldType::EntityRef:
      *reinterpret_cast<Entity *>(at) = other;
      break;
    case ComponentFieldType::Enum:
      for (const std::string &name : field.enumerators) {
        const u64 hash = mosaic::serialize::ComponentNameHash(name);
        if (hash != field.enum_hash(at)) {
          field.enum_from_hash(at, hash);
          break;
        }
      }
      break;
    default:
      break;
    }
  }
}

} /* namespace */

TEST_CASE("A saved and a restored world serialize to identical bytes") {
  using namespace mosaic::ecs;
  const TypeRegistry registry;
  World world;

  /* Free and reuse indices first, so index order differs from creation order. */
  std::vector<Entity> scratch;
  for (int i = 0; i < 8; ++i)
    scratch.push_back(world.Create());
  const Entity stale = scratch[2];
  for (const std::size_t i : {std::size_t{5}, std::size_t{2}, std::size_t{6}})
    world.Destroy(scratch[i]);

  const Entity root = Named(world, "root");
  const Entity first = Named(world, "first");
  const Entity second = Named(world, "second");
  const Entity edge_only = Named(world, "edge only");
  const Entity links_only = Named(world, "links only");
  const Entity links_parent = Named(world, "links parent");
  REQUIRE(mosaic::world::TrySetParent(world, first, root));
  REQUIRE(mosaic::world::TrySetParent(world, second, root));
  world.AddRelation<ChildOf>(edge_only, root);
  world.Add<HierarchyComponent>(links_parent).first_child = links_only;
  world.Add<HierarchyComponent>(links_only).parent = links_parent;
  /* A transform without a world transform, and a dangling reference. */
  world.Add<TransformComponent>(first).position = {1.0f, 2.0f, 3.0f};
  world.Add<FolderComponent>(second);
  world.Add<HierarchyComponent>(scratch[7]).parent = stale;

  const std::vector<u8> saved = Snapshot(world, registry);
  CHECK(Snapshot(world, registry) == saved);

  const auto check_restored = [&](World &restored) {
    const Entity new_root = FindNamed(restored, "root");
    for (const char *name : {"first", "second", "edge only"}) {
      const Entity child = FindNamed(restored, name);
      CHECK(restored.Targets<ChildOf>(child).size() == 1u);
      CHECK(restored.Get<HierarchyComponent>(child).parent == new_root);
    }
    CHECK(restored.Get<HierarchyComponent>(FindNamed(restored, "links only")).parent ==
          FindNamed(restored, "links parent"));
    CHECK(restored.Get<TransformComponent>(FindNamed(restored, "first")).position.z == 3.0f);
    CHECK(restored.Has<WorldTransformComponent>(FindNamed(restored, "first")));
  };

  SUBCASE("into an empty world") {
    World restored;
    REQUIRE(mosaic::serialize::LoadWorldFromBlob(restored, registry, saved).has_value());
    check_restored(restored);
    CHECK(Snapshot(restored, registry) == saved);
  }
  SUBCASE("into the cleared world, repeatedly") {
    for (int round = 0; round < 3; ++round) {
      world.Destroy(FindNamed(world, "second"));
      (void)Named(world, "spawned while playing");
      world.Clear();
      REQUIRE(mosaic::serialize::LoadWorldFromBlob(world, registry, saved).has_value());
      check_restored(world);
      CHECK(Snapshot(world, registry) == saved);
    }
  }
  SUBCASE("beside entities already there") {
    World target;
    std::vector<Entity> previous;
    for (int i = 0; i < 5; ++i)
      previous.push_back(Named(target, "previous"));
    REQUIRE(mosaic::world::TrySetParent(target, previous[1], previous[0]));
    target.Destroy(previous[3]);
    const u64 before = target.EntityCount();
    REQUIRE(mosaic::serialize::LoadWorldFromBlob(target, registry, saved).has_value());
    CHECK(target.Get<HierarchyComponent>(previous[1]).parent == previous[0]);
    check_restored(target);
    CHECK(target.EntityCount() > before);
    for (const std::size_t i : {std::size_t{1}, std::size_t{0}, std::size_t{2}, std::size_t{4}})
      target.Destroy(previous[i]);
    CHECK(Snapshot(target, registry) == saved);
  }
}

TEST_CASE("Every reflected engine component survives a byte-identical round trip") {
  using namespace mosaic::ecs;
  TypeRegistry registry;
  const auto add = [&registry]<typename T>(const char *name) {
    REQUIRE(registry.Register<T>(name, name, "Test").has_value());
  };
  add.operator()<mosaic::ai::CrowdAgentComponent>("crowd_agent");
  add.operator()<mosaic::ai::PerceptionComponent>("perception");
  add.operator()<mosaic::ai::PerceptionTargetComponent>("perception_target");
  add.operator()<mosaic::ai::NavMeshAgentComponent>("nav_agent");
  add.operator()<AnimatorComponent>("animator");
  add.operator()<AnimationGraphComponent>("animation_graph");
  add.operator()<AudioSourceComponent>("audio_source");
  add.operator()<AudioListenerComponent>("audio_listener");
  add.operator()<SpriteComponent>("sprite");
  add.operator()<SpriteAnimationComponent>("sprite_animation");
  add.operator()<UIRectComponent>("ui_rect");
  add.operator()<TextComponent>("text");
  add.operator()<ParticleEmitterComponent>("particle_emitter");
  add.operator()<TilemapComponent>("tilemap");
  add.operator()<ButtonComponent>("button");
  add.operator()<PanelComponent>("panel");
  add.operator()<UINodeComponent>("ui_node");
  add.operator()<UISlotComponent>("ui_slot");
  add.operator()<UILayoutBoxComponent>("ui_layout_box");
  add.operator()<UICanvasComponent>("ui_canvas");
  add.operator()<UIVerticalBoxComponent>("ui_vertical_box");
  add.operator()<UIHorizontalBoxComponent>("ui_horizontal_box");
  add.operator()<LightComponent>("light");
  add.operator()<CameraComponent>("camera");
  add.operator()<RenderMeshRefComponent>("render_mesh");
  add.operator()<ColliderComponent>("collider");
  add.operator()<RigidbodyComponent>("rigidbody");
  add.operator()<JointComponent>("joint");
  add.operator()<MeshColliderComponent>("mesh_collider");
  add.operator()<CharacterControllerComponent>("character_controller");

  World world;
  const Entity other = Named(world, "other");
  const Entity full = Named(world, "full");
  for (const auto &desc : registry.Types()) {
    if (desc->type_id == ComponentIdFor<NameComponent>() ||
        desc->type_id == ComponentIdFor<HierarchyComponent>() || !desc->add)
      continue;
    Perturb(*desc, static_cast<u8 *>(desc->add(world, full)), other);
  }
  world.Get<TilemapComponent>(full).tiles = {4, 5, 6};
  world.Get<MeshColliderComponent>(full).indices = {0u, 1u, 2u};
  world.Get<mosaic::ai::NavMeshAgentComponent>(full).path = {{1.0f, 2.0f, 3.0f}};
  world.Get<ParticleEmitterComponent>(full).size_over_life.AddKey(0.5f, 2.0f);
  REQUIRE(mosaic::world::TrySetParent(world, full, other));

  const std::vector<u8> saved = Snapshot(world, registry);
  World restored;
  const auto loaded = mosaic::serialize::LoadWorldFromBlob(restored, registry, saved);
  REQUIRE(loaded.has_value());
  CHECK(loaded->component_types_skipped == 0u);
  CHECK(Snapshot(restored, registry) == saved);

  const Entity full_again = FindNamed(restored, "full");
  u32 compared = 0u;
  for (const auto &desc : registry.Types()) {
    /* Entity references get new handles, so only the hierarchy's JSON may differ. */
    if (!desc->write_json || desc->type_id == ComponentIdFor<HierarchyComponent>())
      continue;
    const auto before = desc->write_json(world, full);
    const auto after = desc->write_json(restored, full_again);
    REQUIRE((before.has_value() && after.has_value()));
    CAPTURE(desc->stable_name);
    CHECK(before->Dump() == after->Dump());
    ++compared;
  }
  CHECK(compared >= 30u);
}

TEST_CASE("WorldSerializer: forces NUL termination on corrupt NameComponent blobs") {
  using mosaic::ecs::NameComponent;
  mosaic::serialize::TypeRegistry registry;

  World world;
  const Entity e = world.Create();
  world.Add<NameComponent>(e).Set(std::string(63u, 'Z'));

  std::vector<u8> blob;
  mosaic::serialize::SaveWorldToBlob(world, registry, blob);
  REQUIRE(blob.size() > 24u + 64u);

  const std::string needle(63u, 'Z');
  auto it = std::search(blob.begin() + 24, blob.end(), needle.begin(), needle.end());
  REQUIRE(it != blob.end());
  REQUIRE(static_cast<size_t>(blob.end() - it) >= 64u);
  std::fill_n(it, 64u, static_cast<u8>('A'));

  const u64 hash = mosaic::base::Fnv1a64Bytes(blob.data() + 24u, blob.size() - 24u);
  std::memcpy(blob.data() + 16u, &hash, sizeof(hash));

  World loaded_world;
  const auto loaded = mosaic::serialize::LoadWorldFromBlob(loaded_world, registry, blob);
  REQUIRE(loaded.has_value());
  REQUIRE(loaded_world.EntityCount() == 1u);
  const Entity restored = loaded_world.Entities().front();
  REQUIRE(loaded_world.Has<NameComponent>(restored));
  const auto &nm = loaded_world.Get<NameComponent>(restored);
  CHECK(nm.name[NameComponent::MAX_NAME - 1u] == '\0');
  CHECK(nm.Get().size() == NameComponent::MAX_NAME - 1u);
}

namespace {

struct AliasedTextComponent {
  std::string text;
};

struct FloatNarrowComponent {
  f32 scalar = 0.0f;
  glm::vec3 vec{0.0f, 0.0f, 0.0f};
};

} /* namespace */

REFLECT_COMPONENT(AliasedTextComponent, text)
REFLECT_COMPONENT(FloatNarrowComponent, scalar, vec)

TEST_CASE("WorldSerializer and LoadComponentsFromBlob reject aliased-string OOM amplification") {
  /* Build a small world with 1 entity having a 32 KiB string, then craft a
     blob with 500 entities all aliasing the same single 32 KiB string in strtbl.
     Total blob size is ~36 KiB (budget = max(1 MiB, blob*8) = 1 MiB), while
     decoded strings would require ~16 MiB -> must be rejected cleanly. */
  mosaic::serialize::TypeRegistry registry;
  REQUIRE(registry.Register<AliasedTextComponent>("test.aliased_text", "AliasedText", "Test")
              .has_value());

  const std::string payload(32u * 1024u, 'X');
  constexpr u32 kRecordCount = 500u;

  /* 1) Crafted MOSW world blob with aliased strtbl offset. */
  {
    std::vector<u8> body;
    const auto put_pod = [&body](const auto &v) {
      const auto *p = reinterpret_cast<const u8 *>(&v);
      body.insert(body.end(), p, p + sizeof(v));
    };
    const std::string cname = "test.aliased_text";
    put_pod(static_cast<u32>(cname.size()));
    body.insert(body.end(), cname.begin(), cname.end());
    put_pod(u32{1u}); /* schema_version */
    put_pod(u64{0u}); /* schema_hash */
    put_pod(u32{4u}); /* stride */
    put_pod(u32{1u}); /* field_count */

    const std::string fname = "text";
    put_pod(mosaic::serialize::ComponentNameHash(fname));
    put_pod(static_cast<u32>(fname.size()));
    body.insert(body.end(), fname.begin(), fname.end());
    put_pod(static_cast<u8>(mosaic::serialize::ComponentFieldType::String));
    put_pod(u16{4u}); /* stored_size */
    put_pod(u32{0u}); /* offset */

    std::string strtbl;
    strtbl.push_back('\0');
    strtbl.append(payload);
    strtbl.push_back('\0');
    put_pod(static_cast<u32>(strtbl.size()));
    body.insert(body.end(), strtbl.begin(), strtbl.end());

    put_pod(kRecordCount);
    for (u32 i = 0u; i < kRecordCount; ++i) {
      put_pod(i); /* owner slot */
    }
    for (u32 i = 0u; i < kRecordCount; ++i) {
      put_pod(u32{1u}); /* all records alias strtbl offset 1 */
    }
    put_pod(u32{0u}); /* varblob_size */
    put_pod(u32{0u}); /* relation_chunk_count */

    std::vector<u8> blob;
    const auto put_hdr = [&blob](const auto &v) {
      const auto *p = reinterpret_cast<const u8 *>(&v);
      blob.insert(blob.end(), p, p + sizeof(v));
    };
    put_hdr(u32{0x57534F4Du}); /* MOSW */
    put_hdr(u32{2u});          /* format_version */
    put_hdr(kRecordCount);
    put_hdr(u32{1u}); /* component_chunk_count */
    put_hdr(mosaic::base::Fnv1a64Bytes(body.data(), body.size()));
    blob.insert(blob.end(), body.begin(), body.end());

    World dst;
    const auto res = mosaic::serialize::LoadWorldFromBlob(dst, registry, blob);
    CHECK_FALSE(res.has_value());
    CHECK(dst.EntityCount() == 0u);
  }

  /* 2) Crafted LoadComponentsFromBlob with aliased strtbl offset. */
  {
    World dst;
    std::vector<Entity> owners;
    owners.reserve(kRecordCount);
    for (u32 i = 0u; i < kRecordCount; ++i) {
      owners.push_back(dst.Create());
    }
    const auto desc = mosaic::serialize::DescribeComponent<AliasedTextComponent>(
        "test.aliased_text", "A", "T", 0u);

    std::vector<u8> blob;
    const auto put = [&blob](const auto &v) {
      const auto *p = reinterpret_cast<const u8 *>(&v);
      blob.insert(blob.end(), p, p + sizeof(v));
    };
    put(u32{2u}); /* version */
    put(u32{1u}); /* field_count */
    put(kRecordCount);
    put(u32{4u}); /* stride */
    put(desc.schema_hash);

    /* BlobField */
    put(mosaic::serialize::ComponentNameHash("text"));
    put(static_cast<u8>(mosaic::serialize::ComponentFieldType::String));
    put(u8{0u});
    put(u16{4u});
    put(u32{0u});

    std::string strtbl;
    strtbl.push_back('\0');
    strtbl.append(payload);
    strtbl.push_back('\0');
    put(static_cast<u32>(strtbl.size()));
    blob.insert(blob.end(), strtbl.begin(), strtbl.end());

    for (const Entity e : owners) {
      put(e);
    }
    for (u32 i = 0u; i < kRecordCount; ++i) {
      put(u32{1u});
    }
    put(u32{0u}); /* varblob_size */

    const u32 applied = mosaic::serialize::LoadComponentsFromBlob(dst, desc, blob);
    CHECK(applied < kRecordCount);
  }
}

TEST_CASE("LoadWorldFromBlob rejects duplicate field metadata and out-of-range f32 migrations") {
  /* Duplicate field name / offset in MOSW chunk must be rejected. */
  {
    mosaic::serialize::TypeRegistry registry;
    REQUIRE(registry.Register<FloatNarrowComponent>("test.float_narrow", "FloatNarrow", "Test")
                .has_value());

    std::vector<u8> body;
    const auto put_pod = [&body](const auto &v) {
      const auto *p = reinterpret_cast<const u8 *>(&v);
      body.insert(body.end(), p, p + sizeof(v));
    };
    const std::string cname = "test.float_narrow";
    put_pod(static_cast<u32>(cname.size()));
    body.insert(body.end(), cname.begin(), cname.end());
    put_pod(u32{1u}); /* schema_version */
    put_pod(u64{0u}); /* schema_hash */
    put_pod(u32{8u}); /* stride */
    put_pod(u32{2u}); /* field_count: two fields with duplicate name/offset */

    const std::string fname = "scalar";
    for (u32 i = 0u; i < 2u; ++i) {
      put_pod(mosaic::serialize::ComponentNameHash(fname));
      put_pod(static_cast<u32>(fname.size()));
      body.insert(body.end(), fname.begin(), fname.end());
      put_pod(static_cast<u8>(mosaic::serialize::ComponentFieldType::F32));
      put_pod(u16{4u});
      put_pod(u32{0u});
    }
    put_pod(u32{1u}); /* strtbl_size */
    body.push_back(0u);
    put_pod(u32{0u}); /* record_count */
    put_pod(u32{0u}); /* varblob_size */
    put_pod(u32{0u}); /* relation_chunk_count */

    std::vector<u8> blob;
    const auto put_hdr = [&blob](const auto &v) {
      const auto *p = reinterpret_cast<const u8 *>(&v);
      blob.insert(blob.end(), p, p + sizeof(v));
    };
    put_hdr(u32{0x57534F4Du});
    put_hdr(u32{2u});
    put_hdr(u32{0u});
    put_hdr(u32{1u});
    put_hdr(mosaic::base::Fnv1a64Bytes(body.data(), body.size()));
    blob.insert(blob.end(), body.begin(), body.end());

    World dst;
    CHECK_FALSE(mosaic::serialize::LoadWorldFromBlob(dst, registry, blob).has_value());
  }

  /* Migrated JSON containing 1e300 for f32 / vec3 fields must fail cleanly without UB. */
  {
    mosaic::serialize::TypeRegistry v1_reg;
    REQUIRE(v1_reg.Register<FloatNarrowComponent>("test.float_narrow", "FloatNarrow", "Test")
                .has_value());

    World src;
    const Entity e = src.Create();
    src.Add<FloatNarrowComponent>(e).scalar = 1.0f;

    std::vector<u8> blob;
    mosaic::serialize::SaveWorldToBlob(src, v1_reg, blob);

    mosaic::serialize::TypeRegistry v2_reg;
    auto desc = mosaic::serialize::DescribeComponent<FloatNarrowComponent>(
        "test.float_narrow", "FloatNarrow", "Test", 0u);
    desc.schema_version = 2u;
    REQUIRE(v2_reg.Register(std::move(desc)).has_value());
    REQUIRE(v2_reg
                .RegisterMigrator("test.float_narrow", 1u, 2u,
                                  [](mosaic::JsonValue &j) -> mosaic::VoidResult {
                                    return j.Set("scalar", mosaic::JsonValue(1e300));
                                  })
                .has_value());

    World dst;
    CHECK_FALSE(mosaic::serialize::LoadWorldFromBlob(dst, v2_reg, blob).has_value());
    CHECK(dst.EntityCount() == 0u);
  }
}
