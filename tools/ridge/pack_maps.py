# pack_maps.py OUT SPLIT=FILE [SPLIT=FILE ...] : one map file for NINFER_MUSE_RIDGE from fit_maps.py outputs
import struct, sys
with open(sys.argv[1], "wb") as out:
    out.write(struct.pack("<ii", 0x31474452, len(sys.argv) - 2))
    for item in sys.argv[2:]:
        split, path = item.split("=", 1)
        data = open(path, "rb").read()
        assert struct.unpack("<i", data[:4])[0] == int(split), path
        out.write(data)
