"""What the OpenCL driver reports about the device and about each compiled decoder kernel:
SIMD width the compiler chose (preferred work-group size multiple), private and local
memory per work-group (with the kernel's local-memory arguments set as for a real unit),
the largest allowed work-group, and Intel's spill size and EU layout where the driver
answers those queries. Writes JSON.

    python kinfo.py IDX8_DIR --platform "Intel(R) OpenCL" --configs v3:64,v3:256 --out results/kinfo_X.json
"""

import argparse
import json

import pyopencl as cl

import idx8_cl
import idx8_format as fmt

INTEL_DEVICE = {  # cl_intel_device_attribute_query
    "num_slices": 0x4252,
    "num_sub_slices_per_slice": 0x4253,
    "num_eus_per_sub_slice": 0x4254,
    "num_threads_per_eu": 0x4255,
}
INTEL_SPILL = 0x4109  # CL_KERNEL_SPILL_MEM_SIZE_INTEL


def query(f, *args):
    try:
        v = f(*args)
        return int(v) if isinstance(v, int) else v
    except Exception as e:  # noqa: BLE001 -- a query the driver does not answer is recorded, not fatal
        return f"not answered: {type(e).__name__}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("idx8_dir")
    ap.add_argument("--platform")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = idx8_cl.device(a.platform)
    di = cl.device_info
    r = {
        "device": dev.name,
        "driver": dev.driver_version,
        "max_compute_units": dev.max_compute_units,
        "local_mem_size": dev.local_mem_size,
        "max_work_group_size": dev.max_work_group_size,
        "max_constant_buffer_size": query(dev.get_info, di.MAX_CONSTANT_BUFFER_SIZE),
        "sub_group_sizes": query(dev.get_info, 0x4108),  # CL_DEVICE_SUB_GROUP_SIZES_INTEL
        **{k: query(dev.get_info, v) for k, v in INTEL_DEVICE.items()},
        "kernels": {},
    }
    d = fmt.Dir(a.idx8_dir)
    unit = d.units()[0]
    t = fmt.load_unit(d, unit, fmt.IDX8_FIELDS)
    ix = fmt.idx8_index(t)
    n = int(ix["lengths"].size) * ix["block"]  # weights covered by the index (enough to size the arguments)
    kw = cl.kernel_work_group_info
    for c in a.configs.split(","):
        v, T, *rest = c.split(":")
        dec = idx8_cl.Decoder(dev, int(T), v, tiles=int(rest[0]) if rest else 8)
        u = dec.upload(t, n)
        dec.run(u).wait()  # sets every argument, including the local-memory ones
        k = dec.k_decode
        r["kernels"][c] = {
            "simd_width": query(k.get_work_group_info, kw.PREFERRED_WORK_GROUP_SIZE_MULTIPLE, dev),
            "max_work_group_size": query(k.get_work_group_info, kw.WORK_GROUP_SIZE, dev),
            "local_mem_bytes": query(k.get_work_group_info, kw.LOCAL_MEM_SIZE, dev),
            "private_mem_bytes": query(k.get_work_group_info, kw.PRIVATE_MEM_SIZE, dev),
            "spill_bytes": query(k.get_work_group_info, INTEL_SPILL, dev),
            "work_groups_per_unit": dec.work_groups(int(ix["lengths"].size)),
        }
        print(c, r["kernels"][c], flush=True)
    with open(a.out, "w") as f:
        json.dump(r, f, indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "kernels"}, indent=1))


if __name__ == "__main__":
    main()
