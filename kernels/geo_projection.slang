// kernels/geo_projection.slang

// Convert unit quaternion (w, x, y, z) to 3x3 rotation matrix
[Differentiable]
float3x3 quat_to_rotmat(float4 q)
{
    float w = q.x, x = q.y, y = q.z, z = q.w;
    return float3x3(
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)
    );
}

// Extracts the shortest-axis surface normal oriented toward the camera
[Differentiable]
float3 compute_oriented_gaussian_normal(
    float3 mean_world,
    float4 quat,
    no_diff float3 scale, // Discrete argmin handled via no_diff
    no_diff float3 cam_pos
)
{
    float3x3 R = quat_to_rotmat(quat);

    // Identify the axis with minimum scale (surfel normal direction)
    float3 local_normal = float3(1.0, 0.0, 0.0);
    if (scale.y < scale.x && scale.y <= scale.z) {
        local_normal = float3(0.0, 1.0, 0.0);
    } else if (scale.z < scale.x && scale.z < scale.y) {
        local_normal = float3(0.0, 0.0, 1.0);
    }

    float3 world_normal = normalize(mul(R, local_normal));

    // Flip normal to face the camera ray
    float3 view_dir = normalize(cam_pos - mean_world);
    if (dot(world_normal, view_dir) < 0.0) {
        world_normal = -world_normal;
    }

    return world_normal;
}

[AutoPyBindCUDA]
[CUDAKernel]
[Differentiable]
void extract_normals_kernel(
    DiffTensorView<float> means,
    DiffTensorView<float> quats,
    TensorView<float> scales,
    TensorView<float> cam_pos,
    DiffTensorView<float> out_normals
)
{
    uint3 idx = cudaThreadIdx() + cudaBlockIdx() * cudaBlockDim();
    uint i = idx.x;
    if (i >= means.size(0)) return;

    float3 m = float3(means[i, 0], means[i, 1], means[i, 2]);
    float4 q = float4(quats[i, 0], quats[i, 1], quats[i, 2], quats[i, 3]);
    float3 s = float3(scales[i, 0], scales[i, 1], scales[i, 2]);
    float3 c = float3(cam_pos[0], cam_pos[1], cam_pos[2]);

    float3 n = compute_oriented_gaussian_normal(m, q, s, c);

    out_normals[i, 0] = n.x;
    out_normals[i, 1] = n.y;
    out_normals[i, 2] = n.z;
}
