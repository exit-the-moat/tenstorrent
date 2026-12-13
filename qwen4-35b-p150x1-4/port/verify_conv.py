# flash1: verify converted expert files against the sha256 computed from the bytes in memory before writing.
# Evicts each file from the page cache first (fsync + fadvise DONTNEED, like /opt/ep0/verify_new.sh), so the hash
# reads the disk. Prints VERIFY_OK / VERIFY_FAILED.
import os, sys, json, glob, hashlib, subprocess
d = sys.argv[1]
bad = 0; n = 0
for mf in sorted(glob.glob(os.path.join(d, "L*.manifest.json"))):
    for k, m in json.load(open(mf)).items():
        f = os.path.join(d, m["file"])
        fd = os.open(f, os.O_RDONLY); os.fsync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        res = subprocess.run(["fincore", "--bytes", "--noheadings", "--output", "RES", f], capture_output=True, text=True).stdout.strip()
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(64 << 20), b""):
                h.update(chunk)
        ok = h.hexdigest() == m["sha256"] and os.path.getsize(f) == m["experts"] * m["bytes_per_expert"]
        n += 1; bad += (not ok)
        if not ok or res not in ("0", "0B"):
            print(f"{m['file']}: {'OK' if ok else 'MISMATCH'} (resident before read: {res})", flush=True)
        fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
print(f"{n} files, {bad} bad", "VERIFY_OK" if bad == 0 and n > 0 else "VERIFY_FAILED", flush=True)
