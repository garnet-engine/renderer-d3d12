require "spec"
require "../src/garnet-renderer-d3d12"

private alias G = Garnet::Graphics

private def two_texels(left : Tuple(Int32, Int32, Int32), right : Tuple(Int32, Int32, Int32)) : G::Texture
  bytes = Bytes[left[0], left[1], left[2], 255, right[0], right[1], right[2], 255]
  G::Texture.new(G::Image.new(2, 1, bytes, color_space: G::ColorSpace::Linear))
end

# A full-target plane whose UV set 0 stays on the left texel. Set 1 runs
# left to right, set 2 right to left and set 3 stays on the right texel.
private def uv_set_mesh(extra : Bool = true) : G::Mesh3D
  constant = G::Stream(Float32).new([0.25_f32, 0.5_f32] * 4)
  across = G::Stream(Float32).new([0_f32, 0_f32, 0_f32, 1_f32, 1_f32, 0_f32, 1_f32, 1_f32])
  mirrored = G::Stream(Float32).new([1_f32, 0_f32, 1_f32, 1_f32, 0_f32, 0_f32, 0_f32, 1_f32])
  right = G::Stream(Float32).new([0.75_f32, 0.5_f32] * 4)
  G::Mesh3D.new(G::Mesh3D::PLANE.positions, G::Mesh3D::PLANE.indices, uvs: constant,
    extra_uvs: extra ? [across, mirrored, right] : [] of G::Stream(Float32))
end

private def uv_set_frame(mesh : G::Mesh3D, material : G::Material3D) : G::Frame3D
  m = Garnet::Math::Mat4
  draw = G::Draw3D.new(mesh, m.identity.translate(-1_f32, 1_f32, -2_f32).scale(2_f32, 2_f32, 1_f32), material: material)
  G::Frame3D.new([draw], m.orthographic(2_f32, 2_f32, 0.1_f32, 10_f32), G::RenderTarget.new(8, 2),
    environment: G::Environment3D.new)
end

# The RGB of the left and right halves of *image*.
private def halves(image : G::Image) : Tuple(Array(Int32), Array(Int32))
  sample = ->(x : Int32) { Array(Int32).new(3) { |channel| image.pixels[image.row_stride + x * 4 + channel].to_i } }
  {sample.call(1), sample.call(6)}
end

private def red?(rgb : Array(Int32)) : Bool
  rgb[0] > 200 && rgb[1] < 20 && rgb[2] < 20
end

private def green?(rgb : Array(Int32)) : Bool
  rgb[0] < 20 && rgb[1] > 200 && rgb[2] < 20
end

# Draws textures through each UV set with *render* (a frame to its pixels).
private def check_uv_sets(render : G::Frame3D -> G::Image) : Nil
  nearest = G::Sampler3D.new(G::Filter::Nearest)
  colours = two_texels({255, 0, 0}, {0, 255, 0})
  mesh = uv_set_mesh
  unlit = ->(set : Int32) { G::Material3D.new(texture: colours, sampler: nearest, unlit: true, uv_set: set) }
  left, right = halves(render.call(uv_set_frame(mesh, unlit.call(0))))
  {red?(left), red?(right)}.should eq({true, true})
  left, right = halves(render.call(uv_set_frame(mesh, unlit.call(1))))
  {red?(left), green?(right)}.should eq({true, true})
  left, right = halves(render.call(uv_set_frame(mesh, unlit.call(2))))
  {green?(left), red?(right)}.should eq({true, true})
  left, right = halves(render.call(uv_set_frame(mesh, unlit.call(3))))
  {green?(left), green?(right)}.should eq({true, true})
  # A mesh without the set samples set 0.
  left, right = halves(render.call(uv_set_frame(uv_set_mesh(extra: false), unlit.call(1))))
  {red?(left), red?(right)}.should eq({true, true})

  # A lightmap-style occlusion map on UV set 1 darkens only the right half.
  occlusion = two_texels({255, 255, 255}, {0, 0, 0})
  lit = ->(set : Int32) do
    G::Material3D.new(physical: G::PhysicalMaterial3D.new(roughness: 1_f32,
      occlusion_map: G::MaterialMap3D.new(occlusion, nearest, uv_set: set)))
  end
  left, right = halves(render.call(uv_set_frame(mesh, lit.call(1))))
  left[0].should be > 40
  right.max.should be <= 2
  left, right = halves(render.call(uv_set_frame(mesh, lit.call(0))))
  right.should eq(left)
end

describe "Direct3D 12 extra UV sets" do
  it "samples base textures and physical maps through UV sets 1-3" do
    renderer = Garnet::D3D12::Renderer.new
    begin
      check_uv_sets(->(frame : G::Frame3D) { renderer.readback(renderer.render(frame)) })
    ensure
      renderer.close
    end
  end
end
