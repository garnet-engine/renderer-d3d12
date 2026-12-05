require "spec"
require "../src/garnet-renderer-d3d12"

private alias GD = Garnet::Graphics

private def quad_mesh(*, tangents : Bool = false, morph : Bool = false) : GD::Mesh3D
  positions = GD::Stream(Float32).new([
    -1_f32, -1_f32, 0_f32,
    1_f32, -1_f32, 0_f32,
    1_f32, 1_f32, 0_f32,
    -1_f32, 1_f32, 0_f32,
  ])
  normals = GD::Stream(Float32).new([
    0_f32, 0_f32, 1_f32,
    0_f32, 0_f32, 1_f32,
    0_f32, 0_f32, 1_f32,
    0_f32, 0_f32, 1_f32,
  ])
  uvs = GD::Stream(Float32).new([
    0_f32, 0_f32,
    1_f32, 0_f32,
    1_f32, 1_f32,
    0_f32, 1_f32,
  ])
  indices = GD::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32])
  tan = tangents ? GD::Stream(Float32).new([
    1_f32, 0_f32, 0_f32, 1_f32,
    1_f32, 0_f32, 0_f32, 1_f32,
    1_f32, 0_f32, 0_f32, 1_f32,
    1_f32, 0_f32, 0_f32, 1_f32,
  ]) : nil
  morphs = morph ? [GD::MorphTarget3D.new(GD::Stream(Float32).new([
    0_f32, 0_f32, 0.5_f32,
    0_f32, 0_f32, 0.5_f32,
    0_f32, 0_f32, 0.5_f32,
    0_f32, 0_f32, 0.5_f32,
  ]))] : [] of GD::MorphTarget3D
  GD::Mesh3D.new(positions, indices, uvs: uvs, normals: normals, tangents: tan, morph_targets: morphs)
end

private def center_rgb(image : GD::Image) : Tuple(UInt8, UInt8, UInt8)
  px = image.width // 2
  py = image.height // 2
  off = py * image.row_stride + px * 4
  {image.pixels[off], image.pixels[off + 1], image.pixels[off + 2]}
end

describe "Garnet::D3D12::Renderer Tier 1 Graphics" do
  it "exposes modern RendererFeatures and runs GPU compute shaders with storage readback" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      renderer.features.compute?.should be_true
      renderer.features.storage_buffers?.should be_true
      renderer.features.max_lights_per_view.should eq(256)
      renderer.features.max_instances_per_batch.should eq(4096)

      grid = GD::ClusterGrid3D.new(4, 4, 4)
      lights = [GD::Light3D.point(Garnet::Math::Vec3.new(0_f32, 0_f32, -5_f32), 20_f32)]
      pass, grid_buf, _index_buf = grid.build_compute_pass(
        lights, Garnet::Math::Mat4.identity, Garnet::Math::Mat4.perspective(1_f32, 1_f32, 0.1_f32, 100_f32),
        near: 0.1_f32, far: 100_f32
      )
      renderer.dispatch_compute(pass)
      bytes = renderer.readback_storage(grid_buf)
      bytes.size.should eq(grid_buf.byte_size)
      total_hits = (0...(bytes.size // 8)).sum do |idx|
        IO::ByteFormat::LittleEndian.decode(UInt32, bytes[idx * 8 + 4, 4]).to_i64
      end
      total_hits.should be > 0
    ensure
      renderer.close
    end
  end

  it "generates GPU mipmaps by default and renders Forward+ extra lights beyond 8 slots" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      # GPU mipmaps: upload a 4x4 checkerboard texture with mipmaps: true and sample minified.
      pixels = Bytes.new(4 * 4 * 4)
      4.times do |y|
        4.times do |x|
          off = (y * 4 + x) * 4
          val = (x + y).even? ? 255_u8 : 0_u8
          pixels[off] = val
          pixels[off + 1] = val
          pixels[off + 2] = val
          pixels[off + 3] = 255_u8
        end
      end
      img_data = GD::Image.new(4, 4, pixels, color_space: GD::ColorSpace::Linear)
      tex = GD::Texture.new(img_data, mipmaps: true)
      native = renderer.prepare(tex)
      native.levels.should eq(3)

      # Forward+ extra lights (light #12 beyond 8 uniform slots)
      mesh = quad_mesh
      lights = Array(GD::Light3D).new(16) do |idx|
        if idx == 12
          GD::Light3D.point(Garnet::Math::Vec3.new(0_f32, 0_f32, 2_f32), 10_f32,
            color: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32), intensity: 4_f32)
        else
          GD::Light3D.point(Garnet::Math::Vec3.new(50_f32, 50_f32, 50_f32), 1_f32, intensity: 0_f32)
        end
      end
      env = GD::Environment3D.new(ambient: Garnet::Color::BLACK, lights: lights)
      eye = Garnet::Math::Vec3.new(0_f32, 0_f32, 3_f32)
      vp = Garnet::Math::Mat4.orthographic(2_f32, 2_f32, 0.1_f32, 10_f32) *
           Garnet::Math::Mat4.look_at(eye, Garnet::Math::Vec3.new, Garnet::Math::Vec3.new(0_f32, 1_f32, 0_f32))
      frame = GD::Frame3D.new(
        [GD::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: GD::Material3D.new)],
        vp, GD::RenderTarget.new(32, 32), Garnet::Color::BLACK,
        environment: env, eye: eye
      )
      img = renderer.readback(renderer.render(frame))
      r, g, b = center_rgb(img)
      r.should be > 150
      g.should be < 20
      b.should be < 20
    ensure
      renderer.close
    end
  end

  it "renders GPU ProbeVolume3D SH9 irradiance, Alpha3D::Multiply, tangents, morphs, SSR, TAA, MotionBlur3D and async submits" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      mesh = quad_mesh(tangents: true, morph: true)
      bounds = Garnet::Math::Bounds3D.new(Garnet::Math::Vec3.new(-2_f32, -2_f32, -2_f32), Garnet::Math::Vec3.new(2_f32, 2_f32, 2_f32))
      probes = GD::ProbeVolume3D.new(bounds, 2, 2, 2)
      probes.bake([] of GD::Light3D, ambient: Garnet::Color.new(0_f32, 0.8_f32, 0.2_f32, 1_f32))

      env = GD::Environment3D.new(ambient: Garnet::Color::BLACK, lights: [] of GD::Light3D)
      eye = Garnet::Math::Vec3.new(0_f32, 0_f32, 3_f32)
      vp = Garnet::Math::Mat4.orthographic(2_f32, 2_f32, 0.1_f32, 10_f32) *
           Garnet::Math::Mat4.look_at(eye, Garnet::Math::Vec3.new, Garnet::Math::Vec3.new(0_f32, 1_f32, 0_f32))
      phys = GD::Material3D.new(physical: GD::PhysicalMaterial3D.new(metallic: 0_f32, roughness: 1_f32))
      frame = GD::Frame3D.new(
        [GD::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: phys, morph_weights: [0.5_f32])],
        vp, GD::RenderTarget.new(32, 32), Garnet::Color::BLACK,
        environment: env, eye: eye
      )
      frame.probe_volume = probes
      # Exercise multi-frame async submission ring before readback.
      4.times { renderer.render(frame) }
      probe_img = renderer.readback(renderer.render(frame))
      r, g, b = center_rgb(probe_img)
      g.should be > 120
      r.should be < 20
      b.should be > 20

      mul_mat = GD::Material3D.new(tint: Garnet::Color.new(0_f32, 1_f32, 0_f32, 1_f32), alpha: GD::Alpha3D::Multiply, unlit: true)
      mul_frame = GD::Frame3D.new(
        [GD::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: mul_mat)],
        vp, GD::RenderTarget.new(32, 32), Garnet::Color::WHITE,
        environment: env, eye: eye
      )
      mul_img = renderer.readback(renderer.render(mul_frame))
      mr, mg, mb = center_rgb(mul_img)
      mr.should be < 20
      mg.should be > 200
      mb.should be < 20

      post_frame = GD::Frame3D.new(
        [GD::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: GD::Material3D.new(unlit: true, tint: Garnet::Color.new(0.4_f32, 0.6_f32, 0.8_f32, 1_f32)))],
        vp, GD::RenderTarget.new(32, 32), Garnet::Color::BLACK,
        environment: env, eye: eye
      )
      post_frame.ssr = GD::SSR3D.new
      post_frame.taa = GD::TAA3D.new
      post_frame.motion_blur = GD::MotionBlur3D.new(0.5_f32)
      post_img = renderer.readback(renderer.render(post_frame))
      pr, pg, pb = center_rgb(post_img)
      pb.should be > pr
      pg.should be > pr

      # GPU MorphTarget3D vertex displacement
      offscreen_pos = GD::Stream(Float32).new([
        5_f32, -1_f32, 0_f32, 7_f32, -1_f32, 0_f32, 7_f32, 1_f32, 0_f32, 5_f32, 1_f32, 0_f32,
      ])
      shift_delta = GD::Stream(Float32).new([
        -6_f32, 0_f32, 0_f32, -6_f32, 0_f32, 0_f32, -6_f32, 0_f32, 0_f32, -6_f32, 0_f32, 0_f32,
      ])
      morph_mesh = GD::Mesh3D.new(offscreen_pos, GD::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32]),
        morph_targets: [GD::MorphTarget3D.new(shift_delta)])
      unlit_white = GD::Material3D.new(unlit: true, tint: Garnet::Color::WHITE)
      f_unmorphed = GD::Frame3D.new([GD::Draw3D.new(morph_mesh, Garnet::Math::Mat4.identity, material: unlit_white, morph_weights: [0_f32])],
        vp, GD::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: env, eye: eye)
      center_rgb(renderer.readback(renderer.render(f_unmorphed)))[0].should eq(0_u8)
      f_morphed = GD::Frame3D.new([GD::Draw3D.new(morph_mesh, Garnet::Math::Mat4.identity, material: unlit_white, morph_weights: [1_f32])],
        vp, GD::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: env, eye: eye)
      center_rgb(renderer.readback(renderer.render(f_morphed)))[0].should be > 200_u8

      # Box-projected cubemap ReflectionProbe3D
      cube = GD::CubeMapData.solid(2, Garnet::Color.new(0_f32, 0.3_f32, 1_f32, 1_f32))
      refl_probe = GD::ReflectionProbe3D.new(bounds, cubemap: cube, intensity: 1.5_f32)
      mirror = GD::Material3D.new(physical: GD::PhysicalMaterial3D.new(metallic: 1_f32, roughness: 0.05_f32))
      refl_frame = GD::Frame3D.new([GD::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: mirror)],
        vp, GD::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: env, eye: eye)
      refl_frame.reflection_probe = refl_probe
      rr, _rg, rb = center_rgb(renderer.readback(renderer.render(refl_frame)))
      rb.should be > 150_u8
      rr.should be < 20_u8
    ensure
      renderer.close
    end
  end
end
