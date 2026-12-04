require "spec"
require "../src/garnet-renderer-d3d12"

private alias LG = Garnet::Graphics

# Linear texels: top-left red, top-right green, bottom-left blue, bottom-right black.
private def quadrant_lightmap : LG::Texture
  LG::LightmapResult.new(2, 2, [3_f32, 0_f32, 0_f32, 0_f32, 3_f32, 0_f32, 0_f32, 0_f32, 3_f32, 0_f32, 0_f32, 0_f32],
    [true, true, true, true]).to_texture
end

# A full-target plane whose UV set 0 is constant and whose set 1 spans the
# lightmap, top row first.
private def lightmap_plane : LG::Mesh3D
  constant = LG::Stream(Float32).new([0.5_f32, 0.5_f32] * 4)
  across = LG::Stream(Float32).new([0_f32, 0_f32, 0_f32, 1_f32, 1_f32, 0_f32, 1_f32, 1_f32])
  normals = LG::Stream(Float32).new([0_f32, 0_f32, 1_f32] * 4)
  LG::Mesh3D.new(LG::Mesh3D::PLANE.positions, LG::Mesh3D::PLANE.indices, uvs: constant, normals: normals, extra_uvs: [across])
end

private def lightmap_frame(material : LG::Material3D) : LG::Frame3D
  m = Garnet::Math::Mat4
  draw = LG::Draw3D.new(lightmap_plane, m.identity.translate(-1_f32, 1_f32, -2_f32).scale(2_f32, 2_f32, 1_f32), material: material)
  LG::Frame3D.new([draw], m.orthographic(2_f32, 2_f32, 0.1_f32, 10_f32), LG::RenderTarget.new(8, 8),
    environment: LG::Environment3D.new)
end

private def quadrant(image : LG::Image, x : Int32, y : Int32) : Array(Int32)
  Array(Int32).new(3) { |channel| image.pixels[y * image.row_stride + x * 4 + channel].to_i }
end

private def dominant?(rgb : Array(Int32), channel : Int32) : Bool
  rgb[channel] > 30 && rgb.each_with_index.all? { |(value, index)| index == channel || value * 3 < rgb[channel] }
end

# Checks lightmaps with *render* (a frame to its pixels).
private def check_lightmaps(render : LG::Frame3D -> LG::Image) : Nil
  nearest = LG::Sampler3D.new(LG::Filter::Nearest)
  lightmap = LG::Lightmap3D.new(quadrant_lightmap, nearest)
  material = LG::Material3D.new(physical: LG::PhysicalMaterial3D.new(roughness: 1_f32))
  image = render.call(lightmap_frame(material.with_lightmap(lightmap)))
  dominant?(quadrant(image, 2, 2), 0).should be_true
  dominant?(quadrant(image, 6, 2), 1).should be_true
  dominant?(quadrant(image, 2, 6), 2).should be_true
  dark = quadrant(image, 6, 6)
  (dark.max * 4).should be < quadrant(image, 2, 2)[0]

  # Without the lightmap the surface takes the frame's ambient light, the
  # same in every quadrant.
  ambient = render.call(lightmap_frame(material))
  quadrant(ambient, 2, 2).should eq(quadrant(ambient, 6, 6))
  quadrant(ambient, 6, 6).should_not eq(dark)

  # The atlas rectangle picks the top-right texel everywhere; intensity
  # scales it.
  corner = LG::Lightmap3D.new(quadrant_lightmap, nearest, scale_offset: {0.5, 0.5, 0.5, 0}, intensity: 0.05)
  image = render.call(lightmap_frame(material.with_lightmap(corner)))
  {quadrant(image, 2, 2), quadrant(image, 6, 6)}.each { |rgb| dominant?(rgb, 1).should be_true }
  bright = render.call(lightmap_frame(material.with_lightmap(LG::Lightmap3D.new(quadrant_lightmap, nearest, scale_offset: {0.5, 0.5, 0.5, 0}, intensity: 0.1))))
  quadrant(image, 2, 2)[1].should be < quadrant(bright, 2, 2)[1]
end

describe "Direct3D 12 lightmaps" do
  it "lights materials from a lightmap through UV set 1" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      check_lightmaps(->(frame : LG::Frame3D) { renderer.readback(renderer.render(frame)) })
    ensure
      renderer.close
    end
  end
end
