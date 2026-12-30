#include <doctest.h>

#include <string>

#include <mosaic/base/json.hpp>
#include <mosaic/base/reflect.hpp>
#include <mosaic/ecs/components_core.hpp>
#include <mosaic/ecs/world.hpp>
#include <mosaic/scene/prefab.hpp>
#include <mosaic/scene/scene.hpp>
#include <mosaic/ecs/world_hierarchy.hpp>

namespace {

enum class TestFaction : u8 {
  Neutral = 0,
  Friendly = 1,
  Hostile = 2,
};

struct ReflectedStatsComponent {
  bool active = false;
  i32 health = 100;
  u32 armor = 0u;
  f32 move_speed = 1.0f;
  f64 weight = 10.0;
  std::string label;
  glm::vec2 bounds{1.0f, 2.0f};
  glm::vec3 aim_dir{0.0f, 0.0f, 1.0f};
  glm::vec4 tint{1.0f, 1.0f, 1.0f, 1.0f};
  glm::quat orientation{1.0f, 0.0f, 0.0f, 0.0f};
  TestFaction faction = TestFaction::Neutral;
  u8 layer = 0;
};

mosaic::JsonValue Json(std::string_view text) {
  auto parsed = mosaic::JsonValue::Parse(text);
  REQUIRE(parsed.has_value());
  return std::move(*parsed);
}

} /* anonymous namespace */

REFLECT_COMPONENT(ReflectedStatsComponent, active, health, armor, move_speed, weight, label, bounds,
                  aim_dir, tint, orientation, faction, layer)

TEST_SUITE("ScenePrefab") {

  TEST_CASE("Scenes round-trip reflected fields including enums "
            "and glm types") {
    mosaic::serialize::TypeRegistry registry;
    REQUIRE(registry.Register<ReflectedStatsComponent>("reflected_stats", "Stats", "Tests")
                .has_value());

    mosaic::ecs::World src;
    const mosaic::ecs::Entity e = src.Create();
    auto &stats = src.Add<ReflectedStatsComponent>(e);
    stats.active = true;
    stats.health = -42;
    stats.armor = 75u;
    stats.move_speed = 6.25f;
    stats.weight = 84.5;
    stats.label = "ScoutUnit";
    stats.bounds = glm::vec2(2.5f, 4.0f);
    stats.aim_dir = glm::vec3(0.0f, 1.0f, -0.5f);
    stats.tint = glm::vec4(0.2f, 0.4f, 0.6f, 0.8f);
    stats.orientation = glm::quat(0.70710678f, 0.0f, 0.70710678f, 0.0f);
    stats.faction = TestFaction::Hostile;
    stats.layer = 200;

    const mosaic::ecs::Entity entities[] = {e};
    auto doc = mosaic::scene::SerializeScene(src, entities, registry);
    REQUIRE(doc.has_value());

    mosaic::ecs::World dst;
    auto loaded = mosaic::scene::InstantiateScene(dst, doc->View(), registry);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->entities.size() == 1u);

    const auto *out = dst.TryGet<ReflectedStatsComponent>(loaded->entities[0]);
    REQUIRE(out != nullptr);
    CHECK(out->active == true);
    CHECK(out->health == -42);
    CHECK(out->armor == 75u);
    CHECK(out->move_speed == doctest::Approx(6.25f));
    CHECK(out->weight == doctest::Approx(84.5));
    CHECK(out->label == "ScoutUnit");
    CHECK(out->bounds.x == doctest::Approx(2.5f));
    CHECK(out->bounds.y == doctest::Approx(4.0f));
    CHECK(out->aim_dir.x == doctest::Approx(0.0f));
    CHECK(out->aim_dir.y == doctest::Approx(1.0f));
    CHECK(out->aim_dir.z == doctest::Approx(-0.5f));
    CHECK(out->tint.w == doctest::Approx(0.8f));
    CHECK(out->orientation.w == doctest::Approx(0.70710678f));
    CHECK(out->orientation.y == doctest::Approx(0.70710678f));
    CHECK(out->faction == TestFaction::Hostile);
    CHECK(out->layer == 200);
  }

  TEST_CASE("CreatePrefabFromSubtree and InstantiatePrefab preserve hierarchy, "
            "parenting, and root transform overrides") {
    mosaic::serialize::TypeRegistry registry;
    REQUIRE(registry.Register<ReflectedStatsComponent>("reflected_stats", "Stats", "Tests")
                .has_value());

    mosaic::ecs::World author_world;
    const mosaic::ecs::Entity external_parent = author_world.Create();
    const mosaic::ecs::Entity root = author_world.Create();
    const mosaic::ecs::Entity child = author_world.Create();
    const mosaic::ecs::Entity grandchild = author_world.Create();

    author_world.Add<mosaic::ecs::NameComponent>(root).Set("Chassis");
    author_world.Add<mosaic::ecs::NameComponent>(child).Set("Turret");
    author_world.Add<mosaic::ecs::NameComponent>(grandchild).Set("Barrel");

    mosaic::ecs::AddTransform(author_world, root).position = glm::vec3(1.0f, 0.0f, 0.0f);
    mosaic::ecs::AddTransform(author_world, child).position = glm::vec3(0.0f, 2.0f, 0.0f);
    mosaic::ecs::AddTransform(author_world, grandchild).position = glm::vec3(0.0f, 0.0f, 3.0f);

    author_world.Add<ReflectedStatsComponent>(child).armor = 40u;

    REQUIRE(mosaic::world::TrySetParent(author_world, root, external_parent));
    REQUIRE(mosaic::world::TrySetParent(author_world, child, root));
    REQUIRE(mosaic::world::TrySetParent(author_world, grandchild, child));

    auto asset =
        mosaic::scene::CreatePrefabFromSubtree(author_world, root, "tank_prefab", registry);
    REQUIRE(asset.has_value());
    CHECK(asset->id == "tank_prefab");

    mosaic::scene::PrefabRegistry prefabs;
    REQUIRE(prefabs.RegisterPrefab(asset->id, asset->document).has_value());
    CHECK(prefabs.Count() == 1u);
    CHECK(prefabs.FindPrefab("tank_prefab") != nullptr);

    mosaic::ecs::World runtime_world;
    const mosaic::ecs::Entity squad_root = runtime_world.Create();
    mosaic::ecs::AddTransform(runtime_world, squad_root).position = glm::vec3(10.0f, 0.0f, 0.0f);

    mosaic::scene::PrefabInstanceOptions opts{};
    opts.parent = squad_root;
    opts.override_position = true;
    opts.position = glm::vec3(5.0f, 1.0f, -2.0f);
    opts.override_scale = true;
    opts.scale = glm::vec3(2.0f, 2.0f, 2.0f);
    opts.name_prefix = "Alpha_";

    auto inst =
        mosaic::scene::InstantiatePrefab(runtime_world, "tank_prefab", prefabs, registry, opts);
    REQUIRE(inst.has_value());
    REQUIRE(inst->entities.size() == 3u);
    CHECK(inst->root == inst->entities[0]);

    const auto *root_hi = runtime_world.TryGet<mosaic::ecs::HierarchyComponent>(inst->root);
    REQUIRE(root_hi != nullptr);
    CHECK(root_hi->parent == squad_root);

    const auto *root_tc = runtime_world.TryGet<mosaic::ecs::TransformComponent>(inst->root);
    REQUIRE(root_tc != nullptr);
    CHECK(root_tc->position.x == doctest::Approx(5.0f));
    CHECK(root_tc->position.y == doctest::Approx(1.0f));
    CHECK(root_tc->position.z == doctest::Approx(-2.0f));
    CHECK(root_tc->scale.x == doctest::Approx(2.0f));

    const auto *root_name = runtime_world.TryGet<mosaic::ecs::NameComponent>(inst->entities[0]);
    const auto *child_name = runtime_world.TryGet<mosaic::ecs::NameComponent>(inst->entities[1]);
    const auto *grand_name = runtime_world.TryGet<mosaic::ecs::NameComponent>(inst->entities[2]);
    REQUIRE(root_name != nullptr);
    REQUIRE(child_name != nullptr);
    REQUIRE(grand_name != nullptr);
    CHECK(root_name->Get() == "Alpha_Chassis");
    CHECK(child_name->Get() == "Alpha_Turret");
    CHECK(grand_name->Get() == "Alpha_Barrel");

    const auto *child_hi = runtime_world.TryGet<mosaic::ecs::HierarchyComponent>(inst->entities[1]);
    const auto *grand_hi = runtime_world.TryGet<mosaic::ecs::HierarchyComponent>(inst->entities[2]);
    REQUIRE(child_hi != nullptr);
    REQUIRE(grand_hi != nullptr);
    CHECK(child_hi->parent == inst->entities[0]);
    CHECK(grand_hi->parent == inst->entities[1]);

    const auto *child_stats = runtime_world.TryGet<ReflectedStatsComponent>(inst->entities[1]);
    REQUIRE(child_stats != nullptr);
    CHECK(child_stats->armor == 40u);

    CHECK(prefabs.UnregisterPrefab("tank_prefab"));
    CHECK(prefabs.Count() == 0u);
  }

  TEST_CASE("PrefabOverride patches root and named child component fields") {
    mosaic::serialize::TypeRegistry registry;
    REQUIRE(registry.Register<ReflectedStatsComponent>("reflected_stats", "Stats", "Tests")
                .has_value());

    mosaic::JsonValue doc = Json(R"json({
      "schema_version": 1,
      "entities": [
        {"parent": null, "components": {
          "name": {"version": 1, "data": {"name": "Base"}},
          "reflected_stats": {"version": 1, "data":
            {"active": true, "health": 100, "armor": 10, "label": "DefaultBase"}}}},
        {"parent": 0, "components": {
          "name": {"version": 1, "data": {"name": "Shield"}},
          "reflected_stats": {"version": 1, "data":
            {"active": false, "health": 50, "armor": 25, "label": "DefaultShield"}}}}
      ]})json");

    mosaic::scene::PrefabRegistry prefabs;
    REQUIRE(prefabs.RegisterPrefab("outpost", std::move(doc)).has_value());

    mosaic::scene::PrefabInstanceOptions opts{};
    opts.overrides.push_back(mosaic::scene::PrefabOverride{
        .target_entity_name = {},
        .component_name = "reflected_stats",
        .patch = Json(R"json({"health": 250})json"),
    });
    opts.overrides.push_back(mosaic::scene::PrefabOverride{
        .target_entity_name = "Shield",
        .component_name = "reflected_stats",
        .patch = Json(R"json({"active": true, "label": "Reinforced"})json"),
    });

    mosaic::ecs::World world;
    auto inst = mosaic::scene::InstantiatePrefab(world, "outpost", prefabs, registry, opts);
    REQUIRE(inst.has_value());
    REQUIRE(inst->entities.size() == 2u);

    const auto *base_stats = world.TryGet<ReflectedStatsComponent>(inst->entities[0]);
    REQUIRE(base_stats != nullptr);
    CHECK(base_stats->active == true);
    CHECK(base_stats->health == 250);
    CHECK(base_stats->armor == 10u);
    CHECK(base_stats->label == "DefaultBase");

    const auto *shield_stats = world.TryGet<ReflectedStatsComponent>(inst->entities[1]);
    REQUIRE(shield_stats != nullptr);
    CHECK(shield_stats->active == true);
    CHECK(shield_stats->health == 50);
    CHECK(shield_stats->armor == 25u);
    CHECK(shield_stats->label == "Reinforced");
  }

  TEST_CASE("Nested prefabs instantiate cleanly and cyclic prefabs fail "
            "atomically with zero leaked entities") {
    mosaic::serialize::TypeRegistry registry;
    REQUIRE(registry.Register<ReflectedStatsComponent>("reflected_stats", "Stats", "Tests")
                .has_value());

    mosaic::JsonValue weapon_doc = Json(R"json({
      "schema_version": 1,
      "entities": [
        {"parent": null, "components": {
          "name": {"version": 1, "data": {"name": "Gun"}},
          "transform": {"version": 1, "data": {"position": [0, 0, 0]}},
          "reflected_stats": {"version": 1, "data": {"active": true, "armor": 5, "label": "Mk1"}}}}
      ]})json");

    mosaic::JsonValue mech_doc = Json(R"json({
      "schema_version": 1,
      "entities": [
        {"parent": null, "components": {
          "name": {"version": 1, "data": {"name": "Mech"}},
          "transform": {"version": 1, "data": {"position": [0, 0, 0]}}}},
        {"name": "WeaponMount", "parent": 0, "prefab": "weapon_prefab",
         "position": [1.0, 2.0, 3.0],
         "overrides": [{"target_entity_name": "", "component_name": "reflected_stats",
                        "patch": {"armor": 99, "label": "Mk2"}}]}
      ]})json");

    mosaic::scene::PrefabRegistry prefabs;
    REQUIRE(prefabs.RegisterPrefab("weapon_prefab", std::move(weapon_doc)).has_value());
    REQUIRE(prefabs.RegisterPrefab("mech_prefab", std::move(mech_doc)).has_value());

    mosaic::ecs::World world;
    auto mech = mosaic::scene::InstantiatePrefab(world, "mech_prefab", prefabs, registry);
    REQUIRE(mech.has_value());
    REQUIRE(mech->entities.size() == 2u);

    const mosaic::ecs::Entity gun_ent = mech->entities[1];
    const auto *gun_hi = world.TryGet<mosaic::ecs::HierarchyComponent>(gun_ent);
    REQUIRE(gun_hi != nullptr);
    CHECK(gun_hi->parent == mech->root);

    const auto *gun_tc = world.TryGet<mosaic::ecs::TransformComponent>(gun_ent);
    REQUIRE(gun_tc != nullptr);
    CHECK(gun_tc->position.x == doctest::Approx(1.0f));
    CHECK(gun_tc->position.y == doctest::Approx(2.0f));
    CHECK(gun_tc->position.z == doctest::Approx(3.0f));

    const auto *gun_stats = world.TryGet<ReflectedStatsComponent>(gun_ent);
    REQUIRE(gun_stats != nullptr);
    CHECK(gun_stats->armor == 99u);
    CHECK(gun_stats->label == "Mk2");

    /* Cyclic prefab graph: cycle_a -> cycle_b -> cycle_a. */
    mosaic::JsonValue cycle_a = Json(R"json({
      "schema_version": 1,
      "entities": [
        {"parent": null, "components": {"name": {"version": 1, "data": {"name": "A"}}}},
        {"parent": 0, "prefab": "cycle_b"}
      ]})json");
    mosaic::JsonValue cycle_b = Json(R"json({
      "schema_version": 1,
      "entities": [
        {"parent": null, "components": {"name": {"version": 1, "data": {"name": "B"}}}},
        {"parent": 0, "prefab": "cycle_a"}
      ]})json");

    REQUIRE(prefabs.RegisterPrefab("cycle_a", std::move(cycle_a)).has_value());
    REQUIRE(prefabs.RegisterPrefab("cycle_b", std::move(cycle_b)).has_value());

    const std::size_t before_count = world.EntityCount();
    auto cyclic = mosaic::scene::InstantiatePrefab(world, "cycle_a", prefabs, registry);
    CHECK_FALSE(cyclic.has_value());
    CHECK(world.EntityCount() == before_count);
  }

  TEST_CASE("Malformed component payload rolls back all spawned entities "
            "atomically") {
    mosaic::serialize::TypeRegistry registry;
    REQUIRE(registry.Register<ReflectedStatsComponent>("reflected_stats", "Stats", "Tests")
                .has_value());

    mosaic::JsonValue bad_doc = Json(R"json({
      "schema_version": 1,
      "entities": [
        {"parent": null, "components": {
          "name": {"version": 1, "data": {"name": "ValidRoot"}},
          "transform": {"version": 1, "data": {"position": [0, 0, 0]}}}},
        {"parent": 0, "components": {
          "name": {"version": 1, "data": {"name": "BrokenChild"}},
          "reflected_stats": {"version": 1, "data": {"armor": "not_a_number"}}}}
      ]})json");

    mosaic::scene::PrefabRegistry prefabs;
    REQUIRE(prefabs.RegisterPrefab("broken_prefab", std::move(bad_doc)).has_value());

    mosaic::ecs::World world;
    const mosaic::ecs::Entity sentinel = world.Create();
    const std::size_t before_count = world.EntityCount();

    auto res = mosaic::scene::InstantiatePrefab(world, "broken_prefab", prefabs, registry);
    CHECK_FALSE(res.has_value());
    CHECK(res.error().category == mosaic::ErrorCategory::ParseFailure);
    CHECK(world.EntityCount() == before_count);
    CHECK(world.IsValid(sentinel));
  }

  TEST_CASE("Scene rejects 1e300 transform.local_matrix without float-cast-overflow UB") {
    mosaic::serialize::TypeRegistry registry;
    mosaic::JsonValue doc = Json(R"json({
      "schema_version": 1,
      "entities": [{
        "parent": null,
        "components": {
          "transform": {
            "version": 1,
            "data": {
              "local_matrix": [1e300,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]
            }
          }
        }
      }]
    })json");

    mosaic::ecs::World world;
    const auto res = mosaic::scene::InstantiateScene(world, doc.View(), registry);
    CHECK_FALSE(res.has_value());
    CHECK(res.error().category == mosaic::ErrorCategory::ParseFailure);
    CHECK(world.EntityCount() == 0u);
  }

  TEST_CASE("Scene and document links handle invalid UTF-8 error values without aborting") {
    mosaic::serialize::TypeRegistry registry;
    std::string bad_utf8(200u, 'x');
    bad_utf8[0] = static_cast<char>(0xFF);
    bad_utf8[1] = static_cast<char>(0xFE);

    /* Invalid UTF-8 in schema_version error snippet. */
    {
      mosaic::JsonValue doc = mosaic::JsonValue::Object();
      REQUIRE(doc.Set("schema_version", mosaic::JsonValue(std::string_view(bad_utf8))).has_value());
      mosaic::ecs::World world;
      const auto res = mosaic::scene::InstantiateScene(world, doc.View(), registry);
      REQUIRE_FALSE(res.has_value());
      CHECK(res.error().category == mosaic::ErrorCategory::UnsupportedFormat);
      CHECK(res.error().message.size() <= 200u);
    }

    /* Invalid UTF-8 in unknown parent entity name error snippet. */
    {
      mosaic::JsonValue doc = mosaic::JsonValue::Object();
      REQUIRE(doc.Set("schema_version", mosaic::JsonValue(u64{1u})).has_value());
      mosaic::JsonValue entities = mosaic::JsonValue::Array();
      mosaic::JsonValue ent = mosaic::JsonValue::Object();
      REQUIRE(ent.Set("parent", mosaic::JsonValue(std::string_view(bad_utf8))).has_value());
      REQUIRE(entities.Push(std::move(ent)).has_value());
      REQUIRE(doc.Set("entities", std::move(entities)).has_value());

      mosaic::ecs::World world;
      const auto res = mosaic::scene::InstantiateScene(world, doc.View(), registry);
      REQUIRE_FALSE(res.has_value());
      CHECK(res.error().category == mosaic::ErrorCategory::InvalidArgument);
      CHECK(res.error().message.size() <= 220u);
    }
  }

  TEST_CASE("CreatePrefabFromSubtree handles deep chains and cyclic sibling lists iteratively") {
    mosaic::serialize::TypeRegistry registry;

    /* 1) Cyclic next_sibling list must terminate and emit each entity once. */
    {
      mosaic::ecs::World world;
      const mosaic::ecs::Entity root = world.Create();
      const mosaic::ecs::Entity c1 = world.Create();
      const mosaic::ecs::Entity c2 = world.Create();
      REQUIRE(mosaic::world::TrySetParent(world, c1, root));
      REQUIRE(mosaic::world::TrySetParent(world, c2, root));
      /* Corrupt sibling list into a cycle: c2 -> c1 -> c2. */
      world.Get<mosaic::ecs::HierarchyComponent>(c1).next_sibling = c2;
      world.Get<mosaic::ecs::HierarchyComponent>(c2).next_sibling = c1;

      const auto asset = mosaic::scene::CreatePrefabFromSubtree(world, root, "cyclic", registry);
      REQUIRE(asset.has_value());
      const auto entities = asset->document.Find("entities");
      REQUIRE(entities.has_value());
      CHECK(entities->Size() == 3u);
    }

    /* 2) Deep linear hierarchy (2000 levels) completes without stack overflow. */
    {
      mosaic::ecs::World world;
      const mosaic::ecs::Entity root = world.Create();
      mosaic::ecs::Entity prev = root;
      for (u32 i = 0u; i < 2000u; ++i) {
        const mosaic::ecs::Entity next = world.Create();
        REQUIRE(mosaic::world::TrySetParent(world, next, prev));
        prev = next;
      }

      const auto asset = mosaic::scene::CreatePrefabFromSubtree(world, root, "deep", registry);
      REQUIRE(asset.has_value());
      const auto entities = asset->document.Find("entities");
      REQUIRE(entities.has_value());
      CHECK(entities->Size() == 2001u);
    }
  }

  TEST_CASE("Nested prefab inline component overrides preserve real data/version fields and reject "
            "future schema versions") {
    struct EnvelopeFieldComponent {
      std::string data = "default";
      i32 version = 1;
      i32 extra = 0;
    };
    /* Use ReflectedStatsComponent for future-version rejection and a local reflected type?
       Register a custom descriptor with fields named "data" and "version". */
    mosaic::serialize::TypeRegistry registry;
    mosaic::serialize::ComponentTypeDesc desc{};
    desc.stable_name = "test.envelope_fields";
    desc.display_name = "EnvelopeFields";
    desc.group = "Tests";
    desc.type_id = mosaic::ecs::ComponentIdFor<EnvelopeFieldComponent>();
    desc.size = sizeof(EnvelopeFieldComponent);
    desc.align = alignof(EnvelopeFieldComponent);
    desc.schema_version = 1u;
    desc.fields.push_back(mosaic::serialize::ComponentFieldDesc{
        .name = "data",
        .name_hash = mosaic::serialize::ComponentNameHash("data"),
        .type = mosaic::serialize::ComponentFieldType::String,
        .offset = static_cast<u32>(offsetof(EnvelopeFieldComponent, data)),
        .size = sizeof(std::string),
    });
    desc.fields.push_back(mosaic::serialize::ComponentFieldDesc{
        .name = "version",
        .name_hash = mosaic::serialize::ComponentNameHash("version"),
        .type = mosaic::serialize::ComponentFieldType::I32,
        .offset = static_cast<u32>(offsetof(EnvelopeFieldComponent, version)),
        .size = sizeof(i32),
    });
    desc.fields.push_back(mosaic::serialize::ComponentFieldDesc{
        .name = "extra",
        .name_hash = mosaic::serialize::ComponentNameHash("extra"),
        .type = mosaic::serialize::ComponentFieldType::I32,
        .offset = static_cast<u32>(offsetof(EnvelopeFieldComponent, extra)),
        .size = sizeof(i32),
    });
    desc.read_json = [](mosaic::ecs::World &w, mosaic::ecs::Entity e,
                        mosaic::JsonView v) -> mosaic::VoidResult {
      auto &c = w.Has<EnvelopeFieldComponent>(e) ? w.Get<EnvelopeFieldComponent>(e)
                                                 : w.Add<EnvelopeFieldComponent>(e);
      if (const auto d = v.Find("data")) {
        auto s = d->AsString();
        MOSAIC_TRY(s);
        c.data = std::string(*s);
      }
      if (const auto ver = v.Find("version")) {
        auto iv = ver->AsI64();
        MOSAIC_TRY(iv);
        c.version = static_cast<i32>(*iv);
      }
      if (const auto ex = v.Find("extra")) {
        auto iv = ex->AsI64();
        MOSAIC_TRY(iv);
        c.extra = static_cast<i32>(*iv);
      }
      return {};
    };
    REQUIRE(registry.Register(std::move(desc)).has_value());
    REQUIRE(registry.Register<ReflectedStatsComponent>("reflected_stats", "Stats", "Tests")
                .has_value());

    mosaic::scene::PrefabRegistry prefabs;
    REQUIRE(prefabs
                .RegisterPrefab("child_env", Json(R"json({
                  "schema_version": 1,
                  "entities": [{
                    "parent": null,
                    "components": {
                      "test.envelope_fields": {
                        "version": 1,
                        "data": {"data": "base", "version": 7, "extra": 3}
                      }
                    }
                  }]
                })json"))
                .has_value());

    /* Inline bare override with real "data" (string) and "version" (int) fields + "extra". */
    REQUIRE(prefabs
                .RegisterPrefab("parent_env", Json(R"json({
                  "schema_version": 1,
                  "entities": [{
                    "parent": null,
                    "prefab": "child_env",
                    "components": {
                      "test.envelope_fields": {
                        "data": "overridden",
                        "version": 42,
                        "extra": 9
                      }
                    }
                  }]
                })json"))
                .has_value());

    {
      mosaic::ecs::World world;
      const auto inst = mosaic::scene::InstantiatePrefab(world, "parent_env", prefabs, registry);
      REQUIRE(inst.has_value());
      const auto *c = world.TryGet<EnvelopeFieldComponent>(inst->root);
      REQUIRE(c != nullptr);
      CHECK(c->data == "overridden");
      CHECK(c->version == 42);
      CHECK(c->extra == 9);
    }

    /* Unsupported future schema version in nested prefab inline override must be rejected. */
    REQUIRE(prefabs
                .RegisterPrefab("parent_future_ver", Json(R"json({
                  "schema_version": 1,
                  "entities": [{
                    "parent": null,
                    "prefab": "child_env",
                    "components": {
                      "reflected_stats": {
                        "version": 99,
                        "data": {"health": 50}
                      }
                    }
                  }]
                })json"))
                .has_value());

    {
      mosaic::ecs::World world;
      const auto inst =
          mosaic::scene::InstantiatePrefab(world, "parent_future_ver", prefabs, registry);
      REQUIRE_FALSE(inst.has_value());
      CHECK(inst.error().category == mosaic::ErrorCategory::UnsupportedFormat);
    }
  }

} /* TEST_SUITE("ScenePrefab") */
