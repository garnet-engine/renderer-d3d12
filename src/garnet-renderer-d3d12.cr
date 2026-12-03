require "d3d12"
require "garnet-graphics"
require "garnet-jobs"
require "weak_ref"

module Garnet::D3D12::Execution
  alias DX = ::D3D12
  alias LibDX = ::LibD3D12
end

require "./garnet-renderer-d3d12/presentation"
require "./garnet-renderer-d3d12/execution/*"
require "./garnet-renderer-d3d12/renderer"
require "./garnet-renderer-d3d12/mesh3d"
