import numpy as np


def voxel_encode(voxels: np.ndarray, size: int = 32) -> np.ndarray:
    voxels = np.asarray(voxels, dtype=np.int64)
    assert voxels.ndim == 2 and voxels.shape[1] == 3, "voxels shape should be (N,3)"
    assert size == 32, "size=32 (2^5)."
    if (voxels < 0).any() or (voxels >= size).any():
        raise ValueError("xyz should be within [0, 32).")
    x, y, z = voxels[:, 0], voxels[:, 1], voxels[:, 2]
    return (x << 10) | (y << 5) | z


def voxel_decode(indices: np.ndarray, size: int = 32) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64).ravel()
    assert size == 32, "size=32 (2^5)."
    if (indices < 0).any() or (indices >= size**3).any():
        indices = indices.clip(0, size**3 - 1)
        print("index should be within [0, 32768).")
    x = (indices >> 10) & 31
    y = (indices >> 5) & 31
    z = indices & 31
    return np.stack([x, y, z], axis=1)


def ints_to_space_separated_str(arr: np.ndarray) -> str:
    arr = np.asarray(arr, dtype=np.int64).ravel()
    return " ".join(map(str, arr))


def merge_adjacent_to_dash(s: str) -> str:
    if not s.strip():
        return ""
    nums = list(map(int, s.split()))
    nums = sorted(set(nums))
    result = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            result.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = prev = n
    result.append(f"{start}-{prev}" if start != prev else f"{start}")
    return " ".join(result)


def dash_str_to_ints(s: str) -> np.ndarray:
    if not s.strip():
        return np.array([], dtype=np.int64)
    out = []
    for token in s.split():
        if "-" in token:
            a, b = map(int, token.split("-"))
            if a > b:
                a, b = b, a
            out.extend(range(a, b + 1))
        else:
            out.append(int(token))
    return np.array(sorted(set(out)), dtype=np.int64)
