"""Optional public-source check, in memory only. Invoke separately from the offline audit."""
import hashlib
import io
import tarfile
import zipfile

import numpy as np
import requests

import controls as ct

IOP = "https://content.cld.iop.org/journals/2632-3338/5/7/157/revision5/psjad54c6f2.tar.gz"
EVA = "https://data.mendeley.com/public-api/zip/ptffwh2v7b/download/1"
DIGESTS = {
    "dbf2.txt": "cc82fe06c04156194d63830906424d92b2f4e1cb21a7641d95e45acc82a58dd9",
    "A11_objects_comments.txt": "a7ed3727014dd3ba485ab53606ed388c339e20d4a7b3b73e954dbbd27bf7914b",
    "A11_locators_transformed.txt": "005dfacabaab01cd9a9824c0faacceb9a727a32d4035325a988ad7192911fed8",
    "readme.docx": "af9c4d138e1374b201c416ffb0c523fb4918c635c950d18b167878eb0c40bba0",
}


def get(url):
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return io.BytesIO(r.content)


def verify(name, data):
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"unexpected source version: {name}")
    return data


def check_iop():
    with tarfile.open(fileobj=get(IOP), mode="r:gz") as t:
        dbf = verify("dbf2.txt", t.extractfile("dbf2.txt").read())
    for i, (pid, pick) in enumerate(ct.PICKS.items()):
        row, = [s for s in dbf.splitlines() if s[52:68].strip() == b"A11_LRRR"
                and s[69:81].strip().decode() == pid[:-1]]
        if not (row[0:8].strip() == b"1/22/11" and row[358:].strip() == b"Brightest pixel"
                and row[283:357].strip().endswith(pid.encode())):
            raise ValueError("date, comment or product mismatch")
        np.testing.assert_array_equal([int(row[82:86]), int(row[87:92])], pick)
        np.testing.assert_array_equal([float(row[93:104]), float(row[105:116]), float(row[117:128])],
                                      ct.DBF_LLR)
        offsets = [float(row[211:224]), float(row[225:238])]
        np.testing.assert_array_equal(offsets, ct.DBF_OFFSETS[i])
        np.testing.assert_allclose(np.array(pick)+offsets, [float(row[239:253]), float(row[254:269])],
                                   rtol=0, atol=.00001)


def check_eva():
    with zipfile.ZipFile(get(EVA)) as z:
        for name in ("readme.docx", "A11_locators_transformed.txt", "A11_objects_comments.txt"):
            match, = [path for path in z.namelist() if path.split("/")[-1] == name]
            data = verify(name, z.read(match))
    rows = data.decode(errors="replace").splitlines()

    def value(text):
        row, = [s for s in rows if s.strip().endswith(text)]
        return np.array(list(map(float, row.split()[:3])))

    for name, text in (("array", "Array's midpoint"), ("cover", "Cover's midpoint"),
                       ("pse_base", "Center of the seismometer, by solar panels' bottom corners"),
                       ("pse_cylinder", "Center of the main cylinder"),
                       ("upper_fitting_plus_Z", "+Z primary strut upper fitting")):
        np.testing.assert_array_equal(value(text), ct.EVA[name])
    corners = [value("Array's "+s+" corner") for s in
               ("lower southern", "lower northern", "upper northern", "upper southern")]
    np.testing.assert_array_equal(corners, ct.PANEL_CORNERS)
    # Origin is defined as zero in the model. Exported pad mean rounds to -0.0001 m east.
    np.testing.assert_allclose(value("Pads mean point"), ct.EVA["pad_mean"], rtol=0, atol=.0001)


if __name__ == "__main__":
    check_iop()
    print("PASS: Wagner et al., Figure 2 data, both Apollo 11 picks and offsets")
    check_eva()
    print("PASS: Pustynski v1 source hashes, landing gear, panel, cover and PSEP")
