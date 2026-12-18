"""Re-download check: is our extracted CMRxRecon2025 cine_sax.mat byte-identical to the organizer's V2 zip?
The V2 release is one zip split by bytes into 8e9-byte parts on Google Drive (rclone remote `gdrive`). Only two
byte ranges are fetched (rclone cat --offset/--count): the archive tail (zip64 central directory) and the one
target member. They are written at their true offsets into a SPARSE local file of the full archive size, which
`unzip` then reads (it touches only the central directory and that member) and CRC-checks. The extracted
member is compared byte-for-byte (sha256) with our on-disk copy.
    python cmrx25_redownload_check.py <TaskR1|TaskR2|TrainingData> <member path in zip> <our file> <workdir>
"""
import hashlib
import os
import struct
import subprocess
import sys

REMOTE = "gdrive,root_folder_id=1qgT-97N_As0WOP2PiVJsSFDzTIxIBdXU:"
FOLDER = {"TaskR1": "ValidationTestDataTaskR1", "TaskR2": "ValidationTestDataTaskR2", "TrainingData": "TrainingData-updated"}
PART = 8_000_000_000
PW = "CMRxRecon2025Lucky"
RC = os.path.expanduser("~/.local/bin/rclone")


def parts(series):
    out = subprocess.run([RC, "lsl", f"{REMOTE}{FOLDER[series]}"], capture_output=True, text=True, check=True).stdout
    p = {}
    for line in out.splitlines():
        size, name = int(line.split()[0]), line.split(None, 3)[3]
        i = int(name.rsplit("-", 1)[1][:3])
        p[i] = (name, size)
    assert sorted(p) == list(range(len(p))) and all(s == PART for i, (_, s) in p.items() if i < len(p) - 1), p
    return [p[i] for i in range(len(p))]


def fetch(series, plist, off, n, f):
    """Write archive bytes [off, off+n) into the sparse file f at the same offset."""
    while n > 0:
        i, o = divmod(off, PART)
        k = min(n, plist[i][1] - o, 128 << 20)     # 128 MiB chunks: the login node kills a multi-GB buffer
        data = subprocess.run([RC, "cat", f"{REMOTE}{FOLDER[series]}/{plist[i][0]}", "--offset", str(o),
                               "--count", str(k)], capture_output=True, check=True).stdout
        if len(data) == 2 * k:      # TaskR2 parts 020-048 exist twice on Drive under one name: rclone cat
            assert data[:k] == data[k:], "the two Drive copies of this part differ"   # returns both copies
            data = data[:k]
        assert len(data) == k, (len(data), k)
        f.seek(off); f.write(data)
        off, n = off + k, n - k


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    series, member, ours, work = sys.argv[1:5]
    os.makedirs(work, exist_ok=True)
    plist = parts(series)
    total = sum(s for _, s in plist)
    z = os.path.join(work, f"{series}-sparse.zip")
    with open(z, "w+b") as f:
        f.truncate(total)
        tail = 64 << 20
        fetch(series, plist, total - tail, tail, f)
        f.seek(total - tail); t = f.read(tail)
        e = t.rfind(b"PK\x06\x06")                                     # zip64 end of central directory
        assert e >= 0, "no zip64 EOCD in the tail"
        cd_size, cd_off = struct.unpack("<QQ", t[e + 40:e + 56])
        print(f"archive {total} B, {len(plist)} parts, central directory {cd_size} B at {cd_off}", flush=True)
        if cd_off < total - tail:
            fetch(series, plist, cd_off, total - tail - cd_off, f)
        f.seek(cd_off); cd = f.read(cd_size)
    # locate the member in the central directory
    j = cd.find(member.encode())
    assert j > 46, f"{member} not in central directory"
    h = cd[j - 46:j]
    assert h[:4] == b"PK\x01\x02"
    csize, usize = struct.unpack("<II", h[20:28])
    nlen, xlen = struct.unpack("<HH", h[28:32])
    lho = struct.unpack("<I", h[42:46])[0]
    extra = cd[j + nlen:j + nlen + xlen]
    k = extra.find(b"\x01\x00")                                         # zip64 extra field
    vals = list(struct.unpack("<" + "Q" * (struct.unpack("<H", extra[k + 2:k + 4])[0] // 8), extra[k + 4:k + 4 + struct.unpack("<H", extra[k + 2:k + 4])[0]])) if k >= 0 else []
    if usize == 0xFFFFFFFF: usize = vals.pop(0)
    if csize == 0xFFFFFFFF: csize = vals.pop(0)
    if lho == 0xFFFFFFFF: lho = vals.pop(0)
    print(f"member: compressed {csize} B, uncompressed {usize} B, local header at {lho}", flush=True)
    with open(z, "r+b") as f:
        fetch(series, plist, lho, csize + 30 + 4096, f)                # local header + name/extra + data
    out = os.path.join(work, "extracted")
    env = dict(os.environ, UNZIP_DISABLE_ZIPBOMB_DETECTION="TRUE")
    subprocess.run(["unzip", "-o", "-q", "-P", PW, z, member, "-d", out], check=True, env=env)
    a, b = sha(os.path.join(out, member)), sha(os.path.realpath(ours))
    print(f"re-downloaded sha256 {a}\nours          sha256 {b}\nIDENTICAL: {a == b}")


if __name__ == "__main__":
    main()
