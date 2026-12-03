require "garnet-graphics"

private alias PG = Garnet::Graphics

# The built-in Materials3D scenes of graphics-testing's composition spec,
# whose OpenGL renders are checked in there as reference images, and a few
# frames compared with a live OpenGL render.
module MaterialScenes
  # graphics-testing's reference images: the sibling checkout in a
  # workspace, else the installed shard.
  FIXTURES = begin
    sibling = File.expand_path("../../../graphics-testing/spec/fixtures/materials3d", __DIR__)
    Dir.exists?(sibling) ? sibling : File.expand_path("../../lib/garnet-graphics-testing/spec/fixtures/materials3d", __DIR__)
  end

  EXTENT = 64

  def self.texture(width : Int32, height : Int32, linear : Bool = false, & : Int32, Int32 -> Tuple(Int32, Int32, Int32, Int32)) : PG::Texture
    bytes = Bytes.new(width * height * 4)
    height.times do |y|
      width.times do |x|
        r, g, b, a = yield x, y
        pixel = bytes[(y * width + x) * 4, 4]
        pixel[0] = r.to_u8
        pixel[1] = g.to_u8
        pixel[2] = b.to_u8
        pixel[3] = a.to_u8
      end
    end
    PG::Texture.new(PG::Image.new(width, height, bytes, color_space: linear ? PG::ColorSpace::Linear : PG::ColorSpace::SRGB))
  end

  # A UV sphere of *radius* with normals and UVs.
  def self.sphere(radius : Float32, rings = 16, segments = 24) : PG::Mesh3D
    points, normals, uvs, indices = [] of Float32, [] of Float32, [] of Float32, [] of UInt32
    (rings + 1).times do |ring|
      polar = ::Math::PI * ring / rings
      (segments + 1).times do |segment|
        azimuth = 2 * ::Math::PI * segment / segments
        n = {::Math.sin(polar) * ::Math.cos(azimuth), ::Math.cos(polar), ::Math.sin(polar) * ::Math.sin(azimuth)}
        normals.concat(n.map(&.to_f32))
        points.concat(n.map { |value| (value * radius).to_f32 })
        uvs.concat([segment / segments.to_f32, ring / rings.to_f32])
      end
    end
    rings.times do |ring|
      segments.times do |segment|
        a = (ring * (segments + 1) + segment).to_u32
        b = a + segments + 1
        indices.concat([a, a + 1, b, b, a + 1, b + 1])
      end
    end
    PG::Mesh3D.new(PG::Stream(Float32).new(points), PG::Stream(UInt32).new(indices),
      uvs: PG::Stream(Float32).new(uvs), normals: PG::Stream(Float32).new(normals))
  end

  # A subdivided quad in the XZ plane (y = 0) facing up, or in the XY plane facing +z.
  def self.grid(width : Float32, depth : Float32, cells = 8, upright = false) : PG::Mesh3D
    points, normals, uvs, indices = [] of Float32, [] of Float32, [] of Float32, [] of UInt32
    (cells + 1).times do |row|
      (cells + 1).times do |column|
        u, v = column / cells.to_f32, row / cells.to_f32
        x, z = (u - 0.5_f32) * width, (v - 0.5_f32) * depth
        points.concat(upright ? [x, -z, 0_f32] : [x, 0_f32, z])
        normals.concat(upright ? [0_f32, 0_f32, 1_f32] : [0_f32, 1_f32, 0_f32])
        uvs.concat([u, v])
      end
    end
    cells.times do |row|
      cells.times do |column|
        a = (row * (cells + 1) + column).to_u32
        b = a + cells + 1
        indices.concat(upright ? [a, b, a + 1, a + 1, b, b + 1] : [a, b, a + 1, a + 1, b, b + 1])
      end
    end
    PG::Mesh3D.new(PG::Stream(Float32).new(points), PG::Stream(UInt32).new(indices),
      uvs: PG::Stream(Float32).new(uvs), normals: PG::Stream(Float32).new(normals))
  end

  def self.scenes : Array(Tuple(String, Array(PG::Draw3D)))
    m = Garnet::Math::Mat4
    checker = texture(32, 32) { |x, y| ((x // 8 + y // 8) % 2 == 0) ? {200, 150, 90, 255} : {90, 120, 70, 255} }
    bumps = texture(32, 32, linear: true) do |x, y|
      nx = ::Math.sin(x * 0.6) * 0.35
      ny = ::Math.cos(y * 0.45) * 0.35
      {((nx * 0.5 + 0.5) * 255).to_i, ((ny * 0.5 + 0.5) * 255).to_i, 230, (((::Math.sin(x * 0.3) * ::Math.cos(y * 0.3)) * 0.5 + 0.5) * 255).to_i}
    end
    leaf = texture(16, 16) do |x, y|
      inside = (x - 7.5) ** 2 / 36.0 + (y - 7.5) ** 2 / 56.0 < 1.0
      inside ? {60 + x * 6, 150 + y * 4, 50, 255} : {0, 0, 0, 0}
    end
    atlas = texture(32, 32) do |x, y|
      case {x < 16, y < 16}
      when {true, true}  then {120, 170, 70, 255}
      when {false, true} then {150, 130, 100, 255}
      when {true, false} then {210, 200, 150, 255}
      else                    {110, 110, 120, 255}
      end
    end
    splat = texture(16, 16, linear: true) { |x, y| {x * 16, y * 16, 255 - x * 16, 255} }
    ground = PG::Draw3D.new(grid(6_f32, 6_f32), m.identity.translate(0_f32, -1_f32, 0_f32),
      material: PG::Material3D.new(tint: Garnet::Color.new(0.35_f32, 0.32_f32, 0.3_f32, 1_f32),
        physical: PG::PhysicalMaterial3D.new(roughness: 0.8_f32)))
    sphere = sphere(0.9_f32)
    upright = grid(1.8_f32, 1.8_f32, 4, upright: true)
    materials = PG::Materials3D
    [
      {"stylized_lit", [ground, PG::Draw3D.new(sphere, material: materials.stylized_lit(checker, normal_height_map: bumps,
        pom_depth: 0.4_f32, water_y: -0.2_f32))]},
      {"lit_sprite", [ground, PG::Draw3D.new(upright, material: materials.lit_sprite(leaf))]},
      {"terrain_splat", [PG::Draw3D.new(grid(4_f32, 4_f32, 12), m.identity.translate(0_f32, -0.6_f32, 0_f32).rotate_x(0.25_f32),
        material: materials.terrain_splat(atlas, splat, normal_atlas: bumps, water_y: -0.7_f32))]},
      {"stylized_water", [ground, PG::Draw3D.new(sphere, m.identity.translate(0.6_f32, -0.9_f32, 0_f32), material: PG::Material3D.new),
                          PG::Draw3D.new(grid(5_f32, 5_f32, 10), m.identity.translate(0_f32, -0.5_f32, 0_f32),
                            material: materials.stylized_water)]},
      {"foliage_wind", [ground, PG::Draw3D.new(upright, material: materials.foliage_wind(leaf, :canopy, sway_amplitude: 0.6_f32))]},
      {"fire_particle", [ground, PG::Draw3D.new(upright, m.identity.translate(-0.45_f32, 0_f32, 0_f32).scale(0.6_f32, 1_f32, 1_f32),
        material: materials.fire_particle(:flame, age: 0.35_f32, seed: 3_f32)),
                         PG::Draw3D.new(upright, m.identity.translate(0.5_f32, 0_f32, -0.2_f32).scale(0.6_f32, 1_f32, 1_f32),
                           material: materials.fire_particle(:smoke, age: 0.6_f32, seed: 1_f32))]},
      {"light_shaft", [ground, PG::Draw3D.new(upright, m.identity.translate(0_f32, 0.2_f32, 0.3_f32).scale(1.2_f32, 1.4_f32, 1_f32),
        material: materials.light_shaft(intensity: 0.8_f32, seed: 2_f32))]},
    ] of Tuple(String, Array(PG::Draw3D))
  end

  # The lit, fogged and cascade-shadowed frame the references were drawn with.
  def self.frame(draws : Array(PG::Draw3D), msaa : Int32 = 1, *, ssao : PG::SSAO3D? = nil, edges : PG::Edges3D? = nil) : PG::Frame3D
    m = Garnet::Math::Mat4
    v = Garnet::Math::Vec3
    eye = v.new(0.8_f32, 1.1_f32, 3.2_f32)
    view_projection = m.perspective(0.9_f32, 1_f32, 0.1_f32, 20_f32) * m.look_at(eye, v.new(0_f32, -0.2_f32, 0_f32))
    sun = v.new(0.5_f32, 1_f32, 0.6_f32)
    environment = PG::Environment3D.new(Garnet::Color.new(0.25_f32, 0.27_f32, 0.32_f32, 1_f32),
      [PG::Light3D.directional(sun, Garnet::Color.new(1_f32, 0.95_f32, 0.85_f32, 1_f32), 1.2_f32)],
      PG::Fog3D.new(Garnet::Color.new(0.6_f32, 0.65_f32, 0.75_f32, 1_f32), 0.04_f32),
      time: 1.25_f32, wind_strength: 0.7_f32)
    shadow = PG::Shadow3D.cascaded(sun, view_projection, 256, draws, near: 0.1_f32, far: 20_f32)
    target = PG::RenderTarget.new(EXTENT, EXTENT, msaa: msaa)
    PG::Frame3D.new(draws, view_projection, target, Garnet::Color.new(0.1_f32, 0.12_f32, 0.16_f32, 1_f32),
      environment: environment, eye: eye, shadow: shadow, ssao: ssao, edges: edges)
  end

  # Frames rendered by both backends in the parity spec: the default lit
  # material, SSAO with edge lines, and a soft-depth blend.
  def self.parity_frames : Array(Tuple(String, PG::Frame3D))
    m = Garnet::Math::Mat4
    ground = PG::Draw3D.new(grid(6_f32, 6_f32), m.identity.translate(0_f32, -1_f32, 0_f32),
      material: PG::Material3D.new(tint: Garnet::Color.new(0.35_f32, 0.32_f32, 0.3_f32, 1_f32),
        physical: PG::PhysicalMaterial3D.new(roughness: 0.8_f32)))
    ball = PG::Draw3D.new(sphere(0.9_f32), material: PG::Material3D.new(tint: Garnet::Color.new(0.8_f32, 0.4_f32, 0.3_f32, 1_f32)))
    mist = PG::Draw3D.new(grid(1.8_f32, 1.8_f32, 4, upright: true), m.identity.translate(0.3_f32, -0.4_f32, 0.5_f32),
      material: PG::Material3D.new(tint: Garnet::Color.new(0.6_f32, 0.8_f32, 1_f32, 0.6_f32), alpha: :blend, soft_depth: 0.8_f32))
    [
      {"lit", frame([ground, ball])},
      {"ssao and edges", frame([ground, ball], ssao: PG::SSAO3D.new, edges: PG::Edges3D.new)},
      {"soft depth", frame([ground, ball, mist])},
    ]
  end

  # The pixels of *image* as tightly packed RGBA rows.
  def self.pixels(image : PG::Image) : Bytes
    row = image.width * 4
    pixels = Bytes.new(row * image.height)
    source = image.pixels
    pixels.size.times { |index| pixels[index] = source[(index // row) * image.row_stride + index % row] }
    pixels
  end
end
