import lsst.geom
import lsst.skymap.ringsSkyMap
import lsst.sphgeom
import numpy

import argparse
import base64
import json
import lzma
import os
import pickle


def main():
    parser = argparse.ArgumentParser(
        description="""
        (This program is not what general users should run.)
        This program makes `_make_skymap.py` from `skyMap.pickle`.
        To run this program, hscPipe8 is required.
        """,
    )
    parser.add_argument(
        "skyMap_pickle",
        metavar="skyMap.pickle",
        help="Path to skyMap.pickle",
    )
    args = parser.parse_args()

    extract_skymap(args.skyMap_pickle)
    test_skymap(args.skyMap_pickle)


def extract_skymap(skyMap_pickle: str) -> None:
    with open(skyMap_pickle, "rb") as f:
        skymap = pickle.load(f)

    ntracts = len(skymap)
    # R.A. of CRVAL of each tract in degrees
    ra_deg = numpy.empty(shape=(ntracts,), dtype=float)
    # Dec. of CRVAL of each tract in degrees
    dec_deg = numpy.empty(shape=(ntracts,), dtype=float)
    # CD matrix of each tract in degrees/pixels
    cd_deg = numpy.empty(shape=(ntracts, 2, 2), dtype=float)
    # zero-indexed CRPIX of each tract
    crpix0 = numpy.empty(shape=(ntracts, 2), dtype=float)
    # (width, height) of each tract
    tractsize = numpy.empty(shape=(ntracts, 2), dtype=int)
    # border size of each tract
    patchbordersize = numpy.empty(shape=(ntracts,), dtype=int)
    # patch inner size of each tract
    patchinnersize = numpy.empty(shape=(ntracts, 2), dtype=int)

    for tract in skymap:
        tractId = tract.getId()
        wcs = tract.getWcs()

        crval = wcs.getSkyOrigin()
        ra_deg[tractId] = crval.getLongitude().asDegrees()
        dec_deg[tractId] = crval.getLatitude().asDegrees()

        cd_deg[tractId, :, :] = wcs.getCdMatrix()

        pix0 = wcs.getPixelOrigin()
        crpix0[tractId, 0] = pix0.getX()
        crpix0[tractId, 1] = pix0.getY()

        bbox = tract.getBBox()
        if not (bbox.getBeginX() == 0 and bbox.getBeginY() == 0):
            raise RuntimeError("Tract's origin is not (0, 0)")
        tractsize[tractId, 0] = bbox.getWidth()
        tractsize[tractId, 1] = bbox.getHeight()

        patchbordersize[tractId] = tract.getPatchBorder()

        dim = tract.getPatchInnerDimensions()
        patchinnersize[tractId, 0] = dim.getX()
        patchinnersize[tractId, 1] = dim.getY()

    # Because we must treat the north pole in a special manner,
    # we check that it exists at the position we expect it to be.
    if not (dec_deg[-1] == 90.0):
        raise RuntimeError("The last tract is not the north pole.")

    # From CRVAL, calculate the normal vector `t` of the projection plane,
    # the x-axis basis vector `e1` lying in the projection plane,
    # and the y-axis basis vector `e2` lying in the projection plane.
    # The coordinate system made by `e1` and `e2` is the coordinate system
    # that pixel coordinate system is related to by the CD matrix.

    ra_rad  = numpy.radians(ra_deg )
    dec_rad = numpy.radians(dec_deg)
    cos_ra  = numpy.cos(ra_rad )
    sin_ra  = numpy.sin(ra_rad )
    cos_dec = numpy.cos(dec_rad)
    sin_dec = numpy.sin(dec_rad)

    sign = numpy.where(dec_deg == 90.0, -1.0, 1.0)

    t = numpy.empty(shape=(ntracts, 3), dtype=float)
    t[:, 0] = cos_dec * cos_ra
    t[:, 1] = cos_dec * sin_ra
    t[:, 2] = sin_dec

    e1 = numpy.empty(shape=(ntracts, 3), dtype=float)
    e1[:, 0] = -sign * sin_ra
    e1[:, 1] =  sign * cos_ra
    e1[:, 2] = 0.0

    e2 = numpy.empty(shape=(ntracts, 3), dtype=float)
    e2[:, 0] = -sign * sin_dec * cos_ra
    e2[:, 1] = -sign * sin_dec * sin_ra
    e2[:, 2] =  sign * cos_dec

    # CD matrix in radians/pixels
    cd_rad = numpy.radians(cd_deg)
    # inverse of CD matrix in pixels/radians
    cd_inv = numpy.linalg.inv(cd_rad)

    # To get tract size in the form of cos(radius),
    # we prepare four vertices for each tract,
    # convert it to sky coordinate (`v`)
    # and take the dot product between `t` and `v`.

    vertices = numpy.empty(shape=(ntracts, 4, 2), dtype=float)
    for tractid in range(ntracts):
        w, h = tractsize[tractid]
        vertices[tractid] = [
            [  - 0.5,   - 0.5],
            [  - 0.5, h - 0.5],
            [w - 0.5, h - 0.5],
            [w - 0.5,   - 0.5],
        ]

    # shape of `dt` will be (ntracts, npoints, ndim, 1) = (ntracts, 4, 2, 1)
    dt = cd_rad.reshape(ntracts, 1, 2, 2) @ (
        vertices.reshape(ntracts, 4, 2, 1) - crpix0.reshape(ntracts, 1, 2, 1)
    )

    v = t.reshape(ntracts, 1, -1) + e1.reshape(ntracts, 1, -1) * dt[:, :, 0, :] + e2.reshape(ntracts, 1, -1) * dt[:, :, 1, :]
    v /= numpy.linalg.norm(v, axis=-1, keepdims=True)
    cos_radius = t.reshape(ntracts, 1, 1, -1) @ v.reshape(ntracts, 4, -1, 1)
    cos_radius = numpy.min(cos_radius.reshape(ntracts, 4), axis=-1)

    def to_list(arr: numpy.ndarray) -> list:
        """
        Convert ndarray to a nested list
        """
        if len(arr.shape) >= 2:
            return [to_list(elem) for elem in arr]
        if isinstance(arr[0], numpy.floating):
            return [float(elem) for elem in arr]
        elif isinstance(arr[0], numpy.integer):
            return [int(elem) for elem in arr]
        else:
            return list(arr)

    skymap_compressed = lzma.compress(
        json.dumps(
            {
                "tractsize": to_list(tractsize),
                "patchbordersize": to_list(patchbordersize),
                "patchinnersize": to_list(patchinnersize),
                "pixorigin": to_list(crpix0),
                "skyorigin": to_list(t),
                "basisvec_1": to_list(e1),
                "basisvec_2": to_list(e2),
                "cdmatrix_inv": to_list(cd_inv),
                "cos_tractradius": to_list(cos_radius),
            },
        ).encode("utf-8"),
    )

    outputfile = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_skymap_xz.py")
    print(f"writing '{outputfile}' ...")

    with open(outputfile, "w") as f:
        f.write("skymap_compressed = (\n")
        for i in range(0, len(skymap_compressed), 60):
            line = base64.standard_b64encode(skymap_compressed[i:(i + 60)]).decode("ascii")
            f.write(f'    "{line}"\n')
        f.write(')\n')


def test_skymap(skyMap_pickle: str) -> None:
    from _skymap_xz import skymap_compressed

    with open(skyMap_pickle, "rb") as f:
        skymap = pickle.load(f)

    skymap_json = json.loads(
        lzma.decompress(
            base64.standard_b64decode(skymap_compressed),
        ),
    )

    tractsize       = numpy.array(skymap_json["tractsize"      ], dtype=int)
    patchbordersize = numpy.array(skymap_json["patchbordersize"], dtype=int)
    patchinnersize  = numpy.array(skymap_json["patchinnersize" ], dtype=int)
    crpix0          = numpy.array(skymap_json["pixorigin"      ], dtype=float)
    t               = numpy.array(skymap_json["skyorigin"      ], dtype=float)
    e1              = numpy.array(skymap_json["basisvec_1"     ], dtype=float)
    e2              = numpy.array(skymap_json["basisvec_2"     ], dtype=float)
    cd_inv          = numpy.array(skymap_json["cdmatrix_inv"   ], dtype=float)
    cos_radius      = numpy.array(skymap_json["cos_tractradius"], dtype=float)

    ntracts = len(tractsize)

    # random points on the unit sphere
    xyz = numpy.random.uniform(0.125, 1, size=(100_000, 3))
    norm = numpy.linalg.norm(xyz, axis=-1)
    good = (0.125*numpy.sqrt(3) <= norm) & (norm <= 1.0)
    xyz = xyz[good, :] / norm[good].reshape(-1, 1)

    # tract ID for each of the random point
    tractid = numpy.empty(shape=(len(xyz),), dtype=int)
    # position (x, y) in tract for each of the random point
    xy = numpy.empty(shape=(len(xyz), 2), dtype=float)

    # Convert `xyz` to `xy`.
    # Because this loop body consumes lots of memory,
    # we process the array `xyz` chunk by chunk
    for i in range(0, len(xyz), 1024):
        xyz_chunk = xyz[i:(i + 1024)]
        npoints = len(xyz_chunk)

        xyz_dot_t = (
            xyz_chunk.reshape(1, npoints, 1, 3) @ t.reshape(ntracts, 1, 3, 1)
        ).reshape(ntracts, npoints)

        tractid_chunk = numpy.argmax(xyz_dot_t, axis=0)

        # extend vector `xyz` so that its end point will be on the tract plane
        xyz_chunk /= xyz_dot_t[tractid_chunk, numpy.arange(npoints)].reshape(npoints, 1)

        # position in tract
        xy_chunk = numpy.empty(shape=(npoints, 2), dtype=float)
        xy_chunk[:, 0] = (xyz_chunk.reshape(npoints, 1, 3) @ e1[tractid_chunk].reshape(npoints, 3, 1)).reshape(npoints)
        xy_chunk[:, 1] = (xyz_chunk.reshape(npoints, 1, 3) @ e2[tractid_chunk].reshape(npoints, 3, 1)).reshape(npoints)
        xy_chunk = (
            cd_inv[tractid_chunk] @ xy_chunk.reshape(npoints, 2, 1)
        ).reshape(npoints, 2)
        xy_chunk += crpix0[tractid_chunk]

        tractid[i:(i + npoints)] = tractid_chunk
        xy[i:(i + npoints)] = xy_chunk

    # Compare our result with lsst stack's skyToPixel.
    diff = []
    for tid, vec, pos in zip(tractid, xyz, xy):
        pt = skymap[tid].getWcs().skyToPixel(lsst.geom.SpherePoint(lsst.sphgeom.Vector3d(*vec)))
        diff.append(numpy.hypot(pt.getX() - pos[0], pt.getY() - pos[1]))

    print("max.diff. between our skyToPixel and lsst stack's is", max(diff), "pixels.")


if __name__ == "__main__":
    main()
