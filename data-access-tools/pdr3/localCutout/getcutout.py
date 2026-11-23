import astropy.io.fits
import numpy

import argparse
import base64
import contextlib
import csv
import dataclasses
import functools
import getpass
import io
import json
import lzma
import os
import re
import sqlite3
import struct
import sys
import tempfile
import traceback
import urllib.error
import urllib.parse
import urllib.request
import urllib.response
import weakref

from collections.abc import Callable, Generator
from typing import ClassVar, IO, Literal, cast


#
# Configs
#

fileserver = "https://hsc-release.mtk.nao.ac.jp/archive/filetree/"
coadd_pathtemplate_v8 = "{rerun}/deepCoadd-results/{band}/{tractid}/{patchid_x},{patchid_y}/calexp-{band}-{tractid}-{patchid_x},{patchid_y}.fits"
coaddonbg_pathtemplate_v8 = "{rerun}/deepCoadd/{band}/{tractid}/{patchid_x},{patchid_y}.fits"
warp_pathtemplate_v8 = "{rerun}/deepCoadd/{band}/{tractid}/{patchid_x},{patchid_y}/warp-{band}-{tractid}-{patchid_x},{patchid_y}-{visit}.fits"

reruninfos = {
    "pdr3_dud": {
        "coadd": [fileserver, coadd_pathtemplate_v8],
        "coadd/bg": [fileserver, coaddonbg_pathtemplate_v8],
        "warp": [fileserver, warp_pathtemplate_v8],
    },
    "pdr3_dud_rev": {
        "coadd": [fileserver, coadd_pathtemplate_v8],
        "coadd/bg": [fileserver, coaddonbg_pathtemplate_v8],
        "warp": [fileserver, warp_pathtemplate_v8],
    },
    "pdr3_wide": {
        "coadd": [fileserver, coadd_pathtemplate_v8],
        "coadd/bg": [fileserver, coaddonbg_pathtemplate_v8],
        "warp": [fileserver, warp_pathtemplate_v8],
    },
}

available_reruns = [
    "pdr3_dud_rev",
    "pdr3_dud",
    "pdr3_wide",
]

default_rerun = "pdr3_wide"
default_type = "coadd"

default_get_image = True
default_get_mask = False
default_get_variance = False

default_name = "{lineno}_{type}_{ra:.5f}_{dec:+.5f}_{tract}_{filter}"

target_fluxmag0 = 63095734448.01944  # 27 mag


#
# Constants
#

ANYTRACT = -1


ImageType = Literal["coadd", "coadd/bg", "warp"]
Vec3 = numpy.ndarray[tuple[Literal[3]], numpy.dtype[numpy.floating]]
Vec2 = numpy.ndarray[tuple[Literal[2]], numpy.dtype[numpy.floating]]


if os.name == "nt" and not hasattr(os, "lockf"):
    # Define os.lockf() for windows
    import ctypes
    import msvcrt

    def dllimport[**P, R](dll: ctypes.WinDLL) -> Callable[[Callable[P, R]], Callable[P, R]]:
        def GetProcAddress(funcdef: Callable[P, R]) -> Callable[P, R]:
            name = funcdef.__name__
            argtypes = [
                typ for name, typ in funcdef.__annotations__.items() if name != "return"
            ]
            restype = funcdef.__annotations__["return"]
            proto = ctypes.WINFUNCTYPE(restype, *argtypes, use_last_error=True)
            return proto((name, dll))
        return GetProcAddress

    def typedef_struct(classdef: type) -> type[ctypes.Structure]:
        class CStruct(ctypes.Structure):
            pass
        CStruct._fields_ = list(classdef.__annotations__.items())
        return CStruct

    class PTR[T]:
        def __class_getitem__(cls, typ: type) -> type:
            return ctypes.POINTER(typ)

    HANDLE = ctypes.c_void_p
    DWORD  = ctypes.c_uint32
    BOOL   = ctypes.c_int
    ULONG_PTR = ctypes.c_size_t  # MSDN says "typedef ULONG_PTR SIZE_T;"

    @typedef_struct
    class OVERLAPPED:
        Internal     : ULONG_PTR
        InternalHigh : ULONG_PTR
        Offset       : DWORD
        OffsetHigh   : DWORD
        hEvent       : HANDLE

    LOCKFILE_EXCLUSIVE_LOCK = 0x00000002

    @dllimport(ctypes.windll.kernel32)
    def LockFileEx(
        hFile                    : HANDLE         ,
        dwFlags                  : DWORD          ,
        dwReserved               : DWORD          ,
        nNumberOfBytesToLockLow  : DWORD          ,
        nNumberOfBytesToLockHigh : DWORD          ,
        lpOverlapped             : PTR[OVERLAPPED],
    ) -> BOOL:
        pass

    @dllimport(ctypes.windll.kernel32)
    def UnlockFileEx(
        hFile                      : HANDLE         ,
        dwReserved                 : DWORD          ,
        nNumberOfBytesToUnlockLow  : DWORD          ,
        nNumberOfBytesToUnlockHigh : DWORD          ,
        lpOverlapped               : PTR[OVERLAPPED],
    ) -> BOOL:
        pass

    os.F_LOCK = 1
    os.F_ULOCK = 0

    def lockf(fd: int, cmd: int, len: int) -> None:
        """
        Bogus lockf(). `len` argument is always ignored.
        """
        hFile = msvcrt.get_osfhandle(fd)
        overlapped = OVERLAPPED()
        if cmd == os.F_LOCK:
            if not LockFileEx(
                hFile,
                LOCKFILE_EXCLUSIVE_LOCK,
                0,
                0xffff_ffff,
                0xffff_ffff,
                ctypes.byref(overlapped),
            ):
                raise RuntimeError("Failed to lock file")

        elif cmd == os.F_ULOCK:
            if not UnlockFileEx(
                hFile,
                0,
                0xffff_ffff,
                0xffff_ffff,
                ctypes.byref(overlapped),
            ):
                raise RuntimeError("Failed to unlock file")

        else:
            raise ValueError("Invalid `cmd` for lockf().")

    os.lockf = lockf


class FatalRuntimeError(RuntimeError):
    """
    RuntimeError indicating that the program should not proceed any more.
    """
    pass


def cached_method[T, *P, R](maxsize: int|None) -> Callable[[Callable[[T, *P], R]], Callable[[T, *P], R]]:
    def decorator(func: Callable[[T, *P], R]) -> Callable[[T, *P], R]:
        cachename = f"{func.__name__}:cache"
        def wrapper(self: T, *args: *P) -> R:
            cache = getattr(self, cachename, None)
            if cache is None:
                pself = weakref.ref(self)
                def wrapper2(*args2: *P) -> R:
                    return func(pself(), *args2)
                cache = functools.lru_cache(maxsize)(wrapper2)
                setattr(self, cachename, cache)
            return cache(*args)
        return wrapper
    return decorator


@dataclasses.dataclass
class PointInTract:
    """
    Pixel coordinates (x, y) in a tract.

    Origin (x, y) = (0, 0) (not (1, 1)) is at the middle of the bottom-left pixel
    of the whole tract.
    """
    tractid: int
    x      : float
    y      : float


@dataclasses.dataclass
class RectInTract:
    """
    Rectangle in a tract.

    The four edges (left, right, bottom, top) are all inclusive, which means
    that width = right - left + 1 and height = top - bottom + 1.
    It is guaranteed that left <= right and bottom <= top.
    """
    tractid: int
    left   : int
    right  : int
    bottom : int
    top    : int


@dataclasses.dataclass
class RectInPatch:
    """
    Rectangle in a patch.

    Unlike `RectInTract`, the right edge and the top edge are exclusive.
    To make this fact explicit, we say `beginx` and `endx` instead of
    `left` and `right`.
    """
    tractid  : int
    patchid_x: int
    patchid_y: int
    # Patch coordinates
    beginx   : int
    endx     : int  # This edge is exclusive.
    beginy   : int
    endy     : int  # This edge is exclusive.
    # Tract coordinates
    tract_beginx: int
    tract_beginy: int


class SkyMap:
    """
    Information of tracts and patches.

    This class is used to find tracts that contain a rectangle
    in the sky sphere.
    """
    # (width, height) of each tract in pixels
    tractsize       : numpy.ndarray[tuple[int, Literal[2]], numpy.dtype[numpy.integer]]
    # border size of each tract in pixels
    patchbordersize : numpy.ndarray[tuple[int], numpy.dtype[numpy.integer]]
    # patch inner size (width, height) of each tract in pixels
    patchinnersize  : numpy.ndarray[tuple[int, Literal[2]], numpy.dtype[numpy.integer]]
    # CRPIX (zero-indexed) of each tract
    crpix0          : numpy.ndarray[tuple[int, Literal[2]], numpy.dtype[numpy.floating]]
    # CRVAL of each tract in unit 3d vector
    t               : numpy.ndarray[tuple[int, Literal[3]], numpy.dtype[numpy.floating]]
    # x-axis basis of each tract in unit 3d vector
    e1              : numpy.ndarray[tuple[int, Literal[3]], numpy.dtype[numpy.floating]]
    # y-axis basis of each tract in unit 3d vector
    e2              : numpy.ndarray[tuple[int, Literal[3]], numpy.dtype[numpy.floating]]
    # inverse of CD matrix in pixels/radians
    cd_inv          : numpy.ndarray[tuple[int, Literal[2], Literal[2]], numpy.dtype[numpy.floating]]
    # cos(radius) of each tract
    cos_radius      : numpy.ndarray[tuple[int], numpy.dtype[numpy.floating]]

    # magic numbers used in the cache file.
    _float_magic: ClassVar[float] = 1.020335530123777
    _int_magic: ClassVar[int] = 0x5645_5253_494f_4e00 + 1  # "+1" for version number

    def __init__(self) -> None:
        try:
            return self._load()
        except Exception:
            pass

        self._load_xz()

        try:
            self._save()
        except Exception:
            pass

    def find_tracts_containing_radec(self, ra: float, dec: float, tractid: int|None = None) -> list[PointInTract]:
        """
        Find tracts that contain (ra, dec).

        Parameters
        ----------
        ra
            R.A.2000 in degrees.
        dec
            Dec.2000 in degrees.
        tractid
            (optional) Tract ID. If specified, it is the only tract to be found.
            If (ra, dec) is outside the specified tract, the empty list is returned.

        Returns
        -------
        points
            List of PointInTract.
            The elements are arranged in the descending order of goodness:
            the closer the specified point is to the tract center, the better.
        """
        return self.find_tracts_containing_xyz(SkyMap.radec_to_xyz(ra, dec), tractid=tractid)

    def find_tracts_containing_xyz(self, xyz: Vec3, tractid: int|None = None) -> list[PointInTract]:
        """
        Find tracts that contain (ra, dec).

        Parameters
        ----------
        xyz
            Unit vector.
        tractid
            (optional) Tract ID. If specified, it is the only tract to be found.
            If xyz is outside the specified tract, the empty list is returned.

        Returns
        -------
        points
            List of PointInTract.
            The elements are arranged in the descending order of goodness:
            the closer the specified point is to the tract center, the better.
        """
        if (tractid is not None) and tractid >= 0:
            w, h = self.tractsize[tractid]
            x, y = self.xyz_to_pixel(tractid, xyz)
            if (
                -0.5 <= x and x <= w - 0.5
            and -0.5 <= y and y <= h - 0.5
            ):
                return [PointInTract(tractid=int(tractid), x=float(x), y=float(y))]
            else:
                return []

        t = self.t
        ntracts = len(t)

        xyz_dot_t = (
            xyz.reshape(1, 1, 3) @ t.reshape(ntracts, 3, 1)
        ).reshape(ntracts)

        # Multiple tracts may be found for a single (ra, dec)
        (tractids,) = numpy.nonzero(xyz_dot_t >= self.cos_radius)
        num_found = len(tractids)

        # shape (num_found, 3): extension of xyz to each found tract plane
        p = xyz.reshape(1, 3) / xyz_dot_t[tractids].reshape(num_found, 1)

        interm_xy = numpy.empty(shape=(num_found, 2), dtype=float)
        interm_xy[:, 0] = (p.reshape(num_found, 1, 3) @ self.e1[tractids].reshape(num_found, 3, 1)).reshape(num_found)
        interm_xy[:, 1] = (p.reshape(num_found, 1, 3) @ self.e2[tractids].reshape(num_found, 3, 1)).reshape(num_found)

        xy = self.crpix0[tractids] + (self.cd_inv[tractids] @ interm_xy.reshape(num_found, 2, 1)).reshape(num_found, 2)

        tractsize = self.tractsize[tractids]
        good = (
            (-0.5 <= xy[:, 0]) & (xy[:, 0] <= tractsize[:, 0] - 0.5)
            & (-0.5 <= xy[:, 1]) & (xy[:, 1] <= tractsize[:, 1] - 0.5)
        )

        tractids = tractids[good]
        xy = xy[good]

        points = [
            PointInTract(tractid=int(id), x=float(x), y=float(y))
            for id, (x, y) in zip(tractids, xy)
        ]
        points.sort(key=lambda point: -xyz_dot_t[point.tractid])
        return points

    def find_tracts_containing_rect1(self, ra1: float, dec1: float, ra2: float, dec2: float, tractid: int|None = None) -> list[RectInTract]:
        """
        Find tracts that contain the rectangle defined by two diagonal vertices
        (ra1, dec1) and (ra2, dec2).

        Parameters
        ----------
        ra1
            R.A.2000 in degrees.
        dec1
            Dec.2000 in degrees.
        ra2
            R.A.2000 in degrees.
        dec2
            Dec.2000 in degrees.
        tractid
            (optional) Tract ID. If specified, it is the only tract to be found.
            If the rectangle is outside the specified tract, the empty list is returned.

        Returns
        -------
        rects
            List of RectInTract.
            The elements are arranged in the descending order of goodness:
            the closer the specified rect is to the tract center, the better.
        """
        # To arrange the found tracts in the correct order,
        # we use the middle point of the rect to search for tracts.
        ra = numpy.array([ra1, ra2], dtype=float)
        dec = numpy.array([dec1, dec2], dtype=float)
        xyz = self.radec_to_xyz(ra, dec)
        xyz_mid = numpy.sum(xyz, axis=0)
        xyz_mid /= numpy.linalg.norm(xyz_mid)

        rects: list[RectInTract] = []
        for point in self.find_tracts_containing_xyz(xyz_mid, tractid=tractid):
            tractid = point.tractid
            w, h = self.tractsize[tractid]

            points = numpy.round(self.xyz_to_pixel(tractid, xyz)).astype(int)
            left, bottom = numpy.min(points, axis=0)
            if left < 0 or bottom < 0:
                continue
            right, top = numpy.max(points, axis=0)
            if w <= right or h <= top:
                continue

            rects.append(
                RectInTract(
                    tractid = tractid,
                    left    = int(left  ),
                    right   = int(right ),
                    bottom  = int(bottom),
                    top     = int(top   ),
                ),
            )

        return rects

    def find_tracts_containing_rect2(self, ra: float, dec: float, sw: float, sh: float, tractid: int|None = None) -> list[RectInTract]:
        """
        Find tracts that contain the rectangle defined by center (ra, dec),
        semi-width sw, and semi-height sh.

        Parameters
        ----------
        ra
            R.A.2000 in degrees.
        dec
            Dec.2000 in degrees.
        sw
            1/2 width in degrees.
        sh
            1/2 height in degrees.
        tractid
            (optional) Tract ID. If specified, it is the only tract to be found.
            If the rectangle is outside the specified tract, the empty list is returned.

        Returns
        -------
        rects
            List of RectInTract.
            The elements are arranged in the descending order of goodness:
            the closer the specified rect is to the tract center, the better.
        """
        t, e1, e2 = SkyMap.radec_to_t_e1_e2(ra, dec)
        sw_rad = numpy.radians(sw)
        sh_rad = numpy.radians(sh)

        fourpoints_xyz = numpy.empty(shape=(4, 3), dtype=float)
        # rotate vector `t` along vector `e1`, or around vector `e2`, by +-sw_rad
        fourpoints_xyz[0] = SkyMap.rotate(sw_rad * e2, t)
        fourpoints_xyz[1] = SkyMap.rotate(-sw_rad * e2, t)
        # rotate vector `t` along vector `e2`, or around vector `e1`, by +-sh_rad
        fourpoints_xyz[2] = SkyMap.rotate(sh_rad * e1, t)
        fourpoints_xyz[3] = SkyMap.rotate(-sh_rad * e1, t)

        rects: list[RectInTract] = []
        for point in self.find_tracts_containing_xyz(t, tractid=tractid):
            tractid = point.tractid
            fourpoints = numpy.round(self.xyz_to_pixel(tractid, fourpoints_xyz)).astype(int)
            w, h = self.tractsize[tractid]

            left, bottom = numpy.min(fourpoints, axis=0)
            if left < 0 or bottom < 0:
                continue
            right, top = numpy.max(fourpoints, axis=0)
            if w <= right or h <= top:
                continue

            rects.append(
                RectInTract(
                    tractid = tractid,
                    left    = int(left  ),
                    right   = int(right ),
                    bottom  = int(bottom),
                    top     = int(top   ),
                ),
            )

        return rects

    def find_tracts_containing_rect3(self, ra: float, dec: float, sw_pix: float, sh_pix: float, tractid: int|None = None) -> list[RectInTract]:
        """
        Find tracts that contain the rectangle defined by center (ra, dec),
        semi-width sw_pix, and semi-height sh_pix.

        Parameters
        ----------
        ra
            R.A.2000 in degrees.
        dec
            Dec.2000 in degrees.
        sw_pix
            1/2 width in pixels.
        sh_pix
            1/2 height in pixels.
        tractid
            (optional) Tract ID. If specified, it is the only tract to be found.
            If the rectangle is outside the specified tract, the empty list is returned.

        Returns
        -------
        rects
            List of RectInTract.
            The elements are arranged in the descending order of goodness:
            the closer the specified rect is to the tract center, the better.
        """
        sw_pix = abs(sw_pix)
        sh_pix = abs(sh_pix)

        rects: list[RectInTract] = []
        for point in self.find_tracts_containing_radec(ra, dec, tractid=tractid):
            tractid = point.tractid
            w, h = self.tractsize[tractid]
            x = point.x
            y = point.y
            left = int(round(x - sw_pix))
            if left < 0:
                continue
            right = int(round(x + sw_pix))
            if w <= right:
                continue
            bottom = int(round(y - sh_pix))
            if bottom < 0:
                continue
            top = int(round(y + sh_pix))
            if h <= top:
                continue
            rects.append(
                RectInTract(
                    tractid = tractid,
                    left    = left   ,
                    right   = right  ,
                    bottom  = bottom ,
                    top     = top    ,
                ),
            )
        return rects

    def radec_to_pixel(self, tractid: int, ra: numpy.typing.ArrayLike, dec: numpy.typing.ArrayLike) -> numpy.ndarray:
        """
        Convert (ra, dec) to (x, y) in tract `tractid`.

        Origin (x, y) = (0, 0) (not (1, 1)) is at the middle of the bottom-left pixel
        of the whole tract.

        Parameters
        ----------
        tractid
            Tract ID.
        ra
            R.A.2000 in degrees.
        dec
            Dec.2000 in degrees.

        Returns
        -------
        xy
            Pixel position.
        """
        return self.xyz_to_pixel(tractid, SkyMap.radec_to_xyz(ra, dec))

    def split_rect_into_patches(self, rect: RectInTract) -> list[RectInPatch]:
        """
        Split a rectangle into patches.

        Parameters
        ----------
        rect
            Rectangle in a tract.

        Returns
        -------
        rects
            List of rectangle patches.
        """
        tractid = rect.tractid
        tractw, tracth = self.tractsize[tractid]
        patchw, patchh = self.patchinnersize[tractid]
        bordersize = self.patchbordersize[tractid]

        # cast numpy.integer to int
        tractw     = int(tractw    )
        tracth     = int(tracth    )
        patchw     = int(patchw    )
        patchh     = int(patchh    )
        bordersize = int(bordersize)

        left   = rect.left
        right  = rect.right
        bottom = rect.bottom
        top    = rect.top

        left_patchid, left_x = left // patchw, left % patchw
        right_patchid, right_x = right // patchw, right % patchw
        bottom_patchid, bottom_y = bottom // patchh, bottom % patchh
        top_patchid, top_y = top // patchh, top % patchh

        # Because there are border regions around the patch,
        # patch coordinates are in
        # [-bordersize, patchw+bordersize) x [-bordersize, patchh+bordersize).
        # If, for example, `left_x` is around the right edge of the patch,
        # its equivalent point also exists in its right patch.
        # By replacing `left_x` with the equivalent point,
        # we can do without the left patch.

        if left_patchid >= right_patchid:
            pass
        elif left_patchid + 1 == right_patchid:
            if patchw <= left_x + bordersize:
                if right_x < bordersize:
                    # Both `left` and `right` are in border regions.
                    # We choose the patch that `rect` overlaps the more.
                    if patchw - left_x <= right_x:
                        # `rect` overlaps the right patch more than the left patch.
                        left_patchid += 1
                        left_x -= patchw
                    else:
                        # `rect` overlaps the left patch more than the right patch.
                        right_patchid -= 1
                        right_x += patchw
                else:
                    # Only `left` is in the border region.
                    left_patchid += 1
                    left_x -= patchw
            elif right_x < bordersize:  # Note: `elif` on purpose (cf.7 lines below)
                right_patchid -= 1
                right_x += patchw
        else:
            if patchw <= left_x + bordersize:
                left_patchid += 1
                left_x -= patchw
            if right_x < bordersize:  # Note: `if` on purpose (cf. 7 lines above)
                right_patchid -= 1
                right_x += patchw

        if bottom_patchid >= top_patchid:
            pass
        elif bottom_patchid + 1 == top_patchid:
            if patchh <= bottom_y + bordersize:
                if top_y < bordersize:
                    # Both `bottom` and `top` are in border regions.
                    # We choose the patch that `rect` overlaps the more.
                    if patchh - bottom_y <= top_y:
                        # `rect` overlaps the top patch more than the bottom patch.
                        bottom_patchid += 1
                        bottom_y -= patchh
                    else:
                        # `rect` overlaps the bottom patch more than the top patch.
                        top_patchid -= 1
                        top_y += patchh
                else:
                    # Only `bottom` is in the border region.
                    bottom_patchid += 1
                    bottom_y -= patchh
            elif top_y < bordersize:  # Note: `elif` on purpose (cf.7 lines below)
                top_patchid -= 1
                top_y += patchh
        else:
            if patchh <= bottom_y + bordersize:
                bottom_patchid += 1
                bottom_y -= patchh
            if top_y < bordersize:  # Note: `if` on purpose (cf. 7 lines above)
                top_patchid -= 1
                top_y += patchh

        patchid_x_list = list(range(left_patchid, 1 + right_patchid))
        patchid_y_list = list(range(bottom_patchid, 1 + top_patchid))

        beginx_list = [bordersize] * len(patchid_x_list)
        endx_list = [bordersize + patchw] * len(patchid_x_list)
        beginy_list = [bordersize] * len(patchid_y_list)
        endy_list = [bordersize + patchh] * len(patchid_y_list)

        if left_patchid == 0:
            beginx_list[0] = left_x
            endx_list[0] = patchw
        else:
            beginx_list[0] = bordersize + left_x

        if right_patchid == 0:
            endx_list[-1] = right_x + 1
        else:
            endx_list[-1] = bordersize + right_x + 1

        if bottom_patchid == 0:
            beginy_list[0] = bottom_y
            endy_list[0] = patchh
        else:
            beginy_list[0] = bordersize + bottom_y

        if top_patchid == 0:
            endy_list[-1] = top_y + 1
        else:
            endy_list[-1] = bordersize + top_y + 1

        tract_beginx_list = [left]
        for beginx, endx in zip(beginx_list[:-1], endx_list[:-1]):
            tract_beginx_list.append(tract_beginx_list[-1] + (endx - beginx))

        tract_beginy_list = [bottom]
        for beginy, endy in zip(beginy_list[:-1], endy_list[:-1]):
            tract_beginy_list.append(tract_beginy_list[-1] + (endy - beginy))

        return [
            RectInPatch(
                tractid      = tractid,
                patchid_x    = patchid_x,
                patchid_y    = patchid_y,
                beginx       = beginx,
                endx         = endx,
                beginy       = beginy,
                endy         = endy,
                tract_beginx = tract_beginx,
                tract_beginy = tract_beginy,
            )
            for patchid_y, beginy, endy, tract_beginy in zip(patchid_y_list, beginy_list, endy_list, tract_beginy_list)
            for patchid_x, beginx, endx, tract_beginx in zip(patchid_x_list, beginx_list, endx_list, tract_beginx_list)
        ]

    def xyz_to_pixel(
        self,
        tractid: int,
        xyz: numpy.ndarray[tuple[*tuple[int, ...], Literal[3]], numpy.dtype[numpy.floating]],
    ) -> numpy.ndarray[tuple[*tuple[int, ...], Literal[2]], numpy.dtype[numpy.floating]]:
        """
        Convert unit vector(s) xyz to (x, y) in tract `tractid`.

        Origin (x, y) = (0, 0) (not (1, 1)) is at the middle of the bottom-left pixel
        of the whole tract.

        Parameters
        ----------
        tractid
            Tract ID.
        xyz
            Unit vector(s).

        Returns
        -------
        xy
            Pixel position.
        """
        otherdim = xyz.shape[:-1]
        otherdim_ones = (1,) * len(otherdim)

        xyz_dot_t = (
            xyz.reshape(otherdim + (1, 3)) @ self.t[tractid].reshape(otherdim_ones + (3, 1))
        ).reshape(otherdim)

        # extension of xyz to the tract plane
        p = xyz / xyz_dot_t.reshape(otherdim + (1,))

        interm_xy = numpy.empty(shape=otherdim + (2,), dtype=float)
        interm_xy[..., 0] = (p.reshape(otherdim + (1, 3)) @ self.e1[tractid].reshape(otherdim_ones + (3, 1))).reshape(otherdim)
        interm_xy[..., 1] = (p.reshape(otherdim + (1, 3)) @ self.e2[tractid].reshape(otherdim_ones + (3, 1))).reshape(otherdim)

        return (
            self.crpix0[tractid].reshape(otherdim_ones + (2,))
            + (self.cd_inv[tractid].reshape(otherdim_ones + (2, 2)) @ interm_xy.reshape(otherdim + (2, 1))).reshape(otherdim + (2,))
        )

    def _load(self) -> None:
        """
        Load skymap from the cache file.
        """
        dirname = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(dirname, "_skymap.dat")
        memory = numpy.memmap(path, dtype=numpy.uint8, mode="r")

        if memory[:8].view(float)[0] != SkyMap._float_magic:
            raise RuntimeError("`_skymap.dat` has a wrong signature")

        if memory[8:16].view(numpy.int64)[0] != SkyMap._int_magic:
            raise RuntimeError("`_skymap.dat` is of a wrong version")

        numitems = memory[16:24].view(numpy.int64)[0]
        ptr = 24

        NAMELEN = 32
        endptr = ptr + numitems*NAMELEN
        names = memory[ptr:endptr].view((bytes, NAMELEN))
        ptr = endptr

        endptr = ptr + numitems*8
        begins = memory[ptr:endptr].view(numpy.int64)
        ptr = endptr

        endptr = ptr + numitems*8
        ends = memory[ptr:endptr].view(numpy.int64)
        ptr = endptr

        DTYPELEN = 8
        endptr = ptr + numitems*DTYPELEN
        dtypes = memory[ptr:endptr].view((bytes, DTYPELEN))
        ptr = endptr

        endptr = ptr + numitems*8
        ndims = memory[ptr:endptr].view(numpy.int64)
        ptr = endptr

        endptr = ptr + sum(ndims)*8
        shapes = memory[ptr:endptr].view(numpy.int64)
        ptr = endptr

        skymap_dict: dict[bytes, numpy.ndarray] = {}
        shapeptr = 0
        for name, dtype, begin, end, ndim in zip(names, dtypes, begins, ends, ndims):
            shapeend = shapeptr + int(ndim)
            shape = tuple(shapes[shapeptr:shapeend])
            shapeptr = shapeend

            skymap_dict[name] = memory[begin:end].view(dtype).reshape(shape)

        self.tractsize       = skymap_dict[b"tractsize"      ]
        self.patchbordersize = skymap_dict[b"patchbordersize"]
        self.patchinnersize  = skymap_dict[b"patchinnersize" ]
        self.crpix0          = skymap_dict[b"pixorigin"      ]
        self.t               = skymap_dict[b"skyorigin"      ]
        self.e1              = skymap_dict[b"basisvec_1"     ]
        self.e2              = skymap_dict[b"basisvec_2"     ]
        self.cd_inv          = skymap_dict[b"cdmatrix_inv"   ]
        self.cos_radius      = skymap_dict[b"cos_tractradius"]

    def _load_xz(self) -> None:
        """
        Load skymap from the compressed json.
        """
        dirname = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(dirname, "_skymap_xz.py")

        skymap_xz: dict[str, object] = {}
        with open(path) as f:
            exec(f.read(), {}, skymap_xz)

        skymap_json = json.loads(
            lzma.decompress(
                base64.standard_b64decode(skymap_xz["skymap_compressed"]),
            ),
        )

        self.tractsize       = numpy.array(skymap_json["tractsize"      ], dtype=int)
        self.patchbordersize = numpy.array(skymap_json["patchbordersize"], dtype=int)
        self.patchinnersize  = numpy.array(skymap_json["patchinnersize" ], dtype=int)
        self.crpix0          = numpy.array(skymap_json["pixorigin"      ], dtype=float)
        self.t               = numpy.array(skymap_json["skyorigin"      ], dtype=float)
        self.e1              = numpy.array(skymap_json["basisvec_1"     ], dtype=float)
        self.e2              = numpy.array(skymap_json["basisvec_2"     ], dtype=float)
        self.cd_inv          = numpy.array(skymap_json["cdmatrix_inv"   ], dtype=float)
        self.cos_radius      = numpy.array(skymap_json["cos_tractradius"], dtype=float)

    def _save(self) -> None:
        """
        Save skymap to the cache file.
        """
        dirname = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(dirname, "_skymap.dat")

        skymap_dict = {
            "tractsize"      : self.tractsize      ,
            "patchbordersize": self.patchbordersize,
            "patchinnersize" : self.patchinnersize ,
            "pixorigin"      : self.crpix0         ,
            "skyorigin"      : self.t              ,
            "basisvec_1"     : self.e1             ,
            "basisvec_2"     : self.e2             ,
            "cdmatrix_inv"   : self.cd_inv         ,
            "cos_tractradius": self.cos_radius     ,
        }
        skymap_keys = list(skymap_dict.keys())
        ptr = 0

        signature = numpy.array([SkyMap._float_magic], dtype=float)
        ptr += signature.nbytes

        version = numpy.array([SkyMap._int_magic], dtype=numpy.int64)
        ptr += version.nbytes

        numitems = numpy.array([len(skymap_keys)], dtype=numpy.int64)
        ptr += numitems.nbytes

        names = numpy.array(skymap_keys, dtype=(bytes, 32))
        ptr += names.nbytes

        begins = numpy.empty(shape=(len(skymap_keys),), dtype=numpy.int64)
        ptr += begins.nbytes

        ends = numpy.empty(shape=(len(skymap_keys),), dtype=numpy.int64)
        ptr += ends.nbytes

        dtypes = numpy.array(
            [skymap_dict[key].dtype.str for key in skymap_keys],
            dtype=(bytes, 8),
        )
        ptr += dtypes.nbytes

        ndims = numpy.array(
            [skymap_dict[key].ndim for key in skymap_keys],
            dtype=numpy.int64,
        )
        ptr += ndims.nbytes

        shapelist: list[int] = []
        for key in skymap_keys:
            shapelist.extend(skymap_dict[key].shape)
        shapes = numpy.array(shapelist, dtype=numpy.int64)
        ptr += shapes.nbytes

        for i, key in enumerate(skymap_keys):
            arr = skymap_dict[key]
            endptr = ptr + arr.nbytes
            begins[i] = ptr
            ends[i] = endptr
            ptr = endptr

        with create_atomic_file(path) as f:
            f.write(signature)
            f.write(version)
            f.write(numitems)
            f.write(names)
            f.write(begins)
            f.write(ends)
            f.write(dtypes)
            f.write(ndims)
            f.write(shapes)
            for key in skymap_keys:
                f.write(skymap_dict[key])

    @staticmethod
    def radec_to_xyz(ra: numpy.typing.ArrayLike, dec: numpy.typing.ArrayLike) -> numpy.ndarray:
        """
        Convert (ra, dec) to the corresponding unit vector.

        Parameters
        ----------
        ra
            R.A.2000 in degrees.
        dec
            Dec.2000 in degrees.

        Returns
        -------
        xyz
            Unit vector.
        """
        ra_rad  = numpy.radians(ra )
        dec_rad = numpy.radians(dec)

        cos_ra  = numpy.cos(ra_rad )
        sin_ra  = numpy.sin(ra_rad )
        cos_dec = numpy.cos(dec_rad)
        sin_dec = numpy.sin(dec_rad)

        xyz = numpy.empty(
            shape=numpy.broadcast(cos_ra, cos_dec).shape + (3,),
            dtype=float,
        )
        xyz[..., 0] = cos_dec * cos_ra
        xyz[..., 1] = cos_dec * sin_ra
        xyz[..., 2] = sin_dec

        return xyz

    @staticmethod
    def radec_to_t_e1_e2(ra: numpy.typing.ArrayLike, dec: numpy.typing.ArrayLike) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        """
        Convert (ra, dec) to the corresponding unit vector `t`, and
        the basis vectors `e1` and `e2`. `t` is also called `xyz` in other places
        of this program. `t`, `e1` and `e2` are orthogonal to each other.
        `e1` is the unit vector parallel to `ra`. `e2` is the unit vector parallel to
        `dec`.

        Parameters
        ----------
        ra
            R.A.2000 in degrees.
        dec
            Dec.2000 in degrees.

        Returns
        -------
        t
            Unit vector corresponding to (ra, dec).
        e1
            Basis vector of the x-axis lying in the plane tangential at `t`.
        e2
            Basis vector of the y-axis lying in the plane tangential at `t`.
        """
        ra_rad  = numpy.radians(ra )
        dec_rad = numpy.radians(dec)

        cos_ra  = numpy.cos(ra_rad )
        sin_ra  = numpy.sin(ra_rad )
        cos_dec = numpy.cos(dec_rad)
        sin_dec = numpy.sin(dec_rad)

        sign = numpy.where(dec == 90.0, -1.0, 1.0)

        outshape = numpy.broadcast(cos_ra, cos_dec).shape + (3,)

        t = numpy.empty(
            shape=outshape,
            dtype=float,
        )
        t[..., 0] = cos_dec * cos_ra
        t[..., 1] = cos_dec * sin_ra
        t[..., 2] = sin_dec

        e1 = numpy.empty(
            shape=outshape,
            dtype=float,
        )
        e1[..., 0] = -sign * sin_ra
        e1[..., 1] =  sign * cos_ra
        e1[..., 2] = 0.0

        e2 = numpy.empty(
            shape=outshape,
            dtype=float,
        )
        e2[..., 0] = -sign * sin_dec * cos_ra
        e2[..., 1] = -sign * sin_dec * sin_ra
        e2[..., 2] =  sign * cos_dec

        return t, e1, e2

    @staticmethod
    def rotate(axis: Vec3, vec: Vec3) -> Vec3:
        """
        Rotate a vector around `axis` by `norm(axis)` radians.

        Parameters
        ----------
        axis
            Rotation axis. `norm(axis)` is the amount of rotation.
        vec
            Vector to rotate.
        """
        angle = numpy.linalg.norm(axis)

        axis = axis / angle
        axis_axisT = axis.reshape(3, 1) @ axis.reshape(1, 3)

        A = numpy.zeros(shape=(3, 3), dtype=float)
        A[0, 1] = -axis[2]
        A[0, 2] =  axis[1]
        A[1, 0] =  axis[2]
        A[1, 2] = -axis[0]
        A[2, 0] = -axis[1]
        A[2, 1] =  axis[0]

        cos = numpy.cos(angle)
        sin = numpy.sin(angle)

        rot = (
            numpy.diag([cos, cos, cos])
            + (1 - cos) * axis_axisT
            + sin * A
        )

        return rot @ vec


@contextlib.contextmanager
def create_atomic_file(path: str) -> Generator[IO[bytes], None, None]:
    """
    Create a new writable file in a way that multiple processes creating the
    same file won't lead to neither explicit exceptions nor silent catastrophes.

    File is opened with "wb" mode.

    Parameters
    ----------
    path
        File path.

    Returns
    -------
    fileobj
        File object
    """
    dirname = os.path.dirname(os.path.abspath(path))

    umask = os.umask(0)
    os.umask(umask)

    temppath = ""
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=dirname, delete=False) as f:
            temppath = f.name
            os.fchmod(f.fileno(), 0o666 & ~umask)
            yield f
        os.replace(temppath, path)
        temppath = ""
    except Exception:
        if temppath:
            try:
                os.remove(temppath)
            except Exception:
                pass
        raise


def write_fitsfile(hdus: astropy.io.fits.HDUList, path: str) -> None:
    """
    Write an HDU list to a file.

    Parameters
    ----------
    hdus
        HDU list.
    path
        File path.
    """
    with create_atomic_file(path) as f:
        hdus.writeto(f, overwrite=True)


@dataclasses.dataclass(eq=True, frozen=True)
class CoaddId:
    """
    Information sufficient to identify a coadd patch.
    """
    tractid: int
    patchid_x: int
    patchid_y: int
    band: str
    rerun: str

    @property
    def skymapid(self):
        return self.tractid * 1_00_00 + self.patchid_x * 1_00 + self.patchid_y

    def tostr(self, fmt: str) -> str:
        args = dataclasses.asdict(self)
        return fmt.format(**args)


class CacheDB:
    """
    Cache database.

    Parameters
    ----------
    dbpath
        Path to sqlite file.
    """
    dbconn: sqlite3.Connection

    def __init__(self, dbpath: str) -> None:
        INT_MAX = struct.unpack("@I", struct.pack("@i", -1))[0] >> 1
        # SQLite never gives up waiting when timeout=INT_MAX ms.
        # (This fact may not be documented. Read the source files)
        # Because `timeout` parameter in python's interface is in seconds,
        # we divide INT_MAX by 1000. We further add a small fraction to it
        # for fear that `(int)(timeout * 1000)` may be rounded down in the
        # library.
        self.dbconn = sqlite3.connect(
            dbpath,
            timeout=(INT_MAX + 0.25) / 1000.0,
            autocommit=True,
        )

        self._create_dbtables()

    def is_coadd_present(self, coaddid: CoaddId) -> bool|None:
        """
        Test whether a coadd exists either in the cache or in the server.

        Parameters
        ----------
        coaddid
            CoaddId

        Returns
        -------
        present
            Tristate. True (present), False (absent), or None (unknown).
        """
        with self._get_db_cursor(write=False) as cursor:
            cursor.execute(
                """
                SELECT present FROM coadd
                WHERE skymapid = :skymapid AND band = :band AND rerun = :rerun
                """,
                {
                    "skymapid": coaddid.skymapid,
                    "band"    : coaddid.band    ,
                    "rerun"   : coaddid.rerun   ,
                },
            )
            result = list(cursor)
            if result:
                [(present,),] = result
                return bool(present)
            else:
                return None

    def register_coadd(self, coaddid: CoaddId, present: bool|None) -> None:
        """
        Register a coadd.

        The argument `present` being True means that the coadd exists either
        in the cache or in the server. It being False means that the coadd
        does not exist in the cache nor in the server.

        Parameters
        ----------
        coaddid
            CoaddId
        present
            Tristate. True (present), False (absent), or None (unknown).
        """
        if present is None:
            return

        with self._get_db_cursor(write=True) as cursor:
            cursor.execute(
                """
                INSERT INTO coadd(
                    skymapid,
                    band,
                    rerun,
                    present
                )
                VALUES (
                    :skymapid,
                    :band,
                    :rerun,
                    :present
                )
                ON CONFLICT DO UPDATE SET
                    present  = :present
                """,
                {
                    "skymapid": coaddid.skymapid,
                    "band"    : coaddid.band    ,
                    "rerun"   : coaddid.rerun   ,
                    "present" : int(present)    ,
                },
            )

    def _create_dbtables(self) -> None:
        """
        Create necessary tables.
        """
        with self._get_db_cursor(write=True) as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS
                coadd(
                    skymapid Integer,
                    band     Text,
                    rerun    Text,
                    present  Integer /* Boolean */
                )
                """
            )
            cursor.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS
                coadd_pkey
                ON
                coadd(
                    skymapid,
                    band,
                    rerun
                )
                """
            )

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS
                warp(
                    skymapid Integer,
                    band     Text,
                    rerun    Text,
                    visit    Integer,
                    present  Integer /* Boolean */
                )
                """
            )
            cursor.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS
                warp_skymapid_band_rerun_idx
                ON
                warp(
                    skymapid,
                    band,
                    rerun,
                    visit
                )
                """
            )

    @contextlib.contextmanager
    def _get_db_cursor(self, *, write: bool) -> Generator[sqlite3.Cursor, None, None]:
        """
        Begin a transaction to get a database cursor.

        Parameters
        ----------
        write
            If True, the transaction is for writing.
        """
        cursor = self.dbconn.cursor()
        if write:
            cursor.execute(
                """
                BEGIN IMMEDIATE TRANSACTION
                """,
            )
        else:
            cursor.execute(
                """
                BEGIN DEFERRED TRANSACTION
                """,
            )
        try:
            yield cursor
            cursor.execute(
                """
                COMMIT
                """,
            )
        except:
            cursor.execute(
                """
                ROLLBACK
                """,
            )


URLOpenType = Callable[[str, Literal["GET", "HEAD"]], urllib.response.addinfourl]


class URLOpener:
    """
    Open URL.

    Parameters
    ----------
    user
        Username. If None, it will be asked interactively.
    password
        Password. If None, it will be asked interactively.
    numtries
        Number of times user and password are asked.
    """
    def __init__(self, user: str|None, password: str|None, numtries: int = 3) -> None:
        self.user = user or ""
        self.password = password or ""
        self.numtries = numtries
        self.secret = ""

    def __call__(self, url: str, method: Literal["GET", "HEAD"]) -> urllib.response.addinfourl:
        """
        Send a request to the server.

        Parameters
        ----------
        url
            URL.
        method
            "GET" or "HEAD".

        Returns
        -------
        filelike
            File-like object.
        """
        if self.secret:
            return URLOpener._urlopen_basicauth(url, method, self.secret)

        if self.user and self.password:
            numtries = 1
        else:
            numtries = self.numtries

        error = ""

        for i in range(numtries):
            user = self.user
            password = self.password

            if not user:
                user = input("username? ").strip()
                if not user:
                    error = "Username not given."
                    continue

            if not password:
                password = getpass.getpass(prompt="password? ")
                if not password:
                    error = "Password not given."
                    continue

            secret = base64.standard_b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")

            try:
                f = URLOpener._urlopen_basicauth(url, method, secret)
                self.secret = secret
                return f
            except urllib.error.HTTPError as e:
                if e.status != 401:
                    raise

            error = "Authentication failed."

        raise FatalRuntimeError(error)

    @staticmethod
    def _urlopen_basicauth(url: str, method: Literal["GET", "HEAD"], secret: str):
        """
        Send a request to the server (Basic authentication).

        Parameters
        ----------
        url
            URL.
        method
            "GET" or "HEAD".
        secret
            String that follows after "Authorization: Basic "
            in the request header.

        Returns
        -------
        filelike
            File-like object.
        """
        req = urllib.request.Request(
            url,
            method=method,
            headers={
                "Authorization": f"Basic {secret}",
            }
        )
        return urllib.request.urlopen(req)


class FileExplorer:
    """
    This class gets files, either obtaining them through the internet
    or reading them from cache.

    Parameters
    ----------
    urlopen
        Instance of `URLOpener` or a duck like it.
    cache_dir
        Path to the cache directory.
    """
    urlopen: URLOpenType
    cache_dir: str
    dbconn: sqlite3.Connection

    def __init__(self, urlopen: URLOpenType, cache_dir: str) -> None:
        os.makedirs(cache_dir, exist_ok=True)

        self.urlopen = urlopen
        self.cache_dir = cache_dir
        self.db = CacheDB(os.path.join(cache_dir, "cache.db"))

    @cached_method(maxsize=1)
    def find_coadd(
        self,
        coaddid: CoaddId,
    ) -> list[CoaddId]:
        """
        Find coadd patches.

        Currently, this function returns `[coaddid]` if it exists.
        It may be returning multiple elements in future when a functionality
        of searching for unspecified bands and reruns is implemented.

        Parameters
        ----------
        coaddid
            CoaddId.

        Returns
        -------
        coaddids
            Found CoaddId's.
        """
        present = self.db.is_coadd_present(coaddid)
        if present is not None:
            if present:
                return [coaddid]
            else:
                return []

        server, template = reruninfos[coaddid.rerun]["coadd"]
        relpath = coaddid.tostr(template)
        cache_path = os.path.join(self.cache_dir, relpath)
        if os.path.exists(cache_path):
            self.db.register_coadd(coaddid, True)
            return [coaddid]

        present = False
        try:
            with self.urlopen(urllib.parse.urljoin(fileserver, relpath), "HEAD") as f:
                present = True
        except urllib.error.HTTPError as e:
            if e.status != 404:
                raise

        self.db.register_coadd(coaddid, present)
        if present:
            return [coaddid]
        else:
            return []

    def get_image(
        self,
        coaddid: CoaddId,
        type: ImageType
    ) -> astropy.io.fits.HDUList:
        """
        Get a coadd patch.

        Parameters
        ----------
        coaddid
            CoaddId.
        type
            ImageType.

        Returns
        -------
        hdus
            FITS file.
        """
        present = self.db.is_coadd_present(coaddid)
        if (present is not None) and not present:
            raise ValueError(f"coadd patch {coaddid} is absent according to DB.")

        server, template = reruninfos[coaddid.rerun][type]

        relpath = coaddid.tostr(template)
        cache_path = os.path.join(self.cache_dir, relpath)
        try:
            hdus = astropy.io.fits.open(cache_path, uint=True)
            if present is None:
                self.db.register_coadd(coaddid, True)
            return hdus
        except Exception:
            pass

        with FileExplorer._lock_path(cache_path):
            try:
                return astropy.io.fits.open(cache_path, uint=True)
            except Exception:
                pass

            try:
                with self.urlopen(urllib.parse.urljoin(fileserver, relpath), "GET") as f:
                    fitsdata = f.read()
                    if present is None:
                        self.db.register_coadd(coaddid, True)
            except urllib.error.HTTPError as e:
                if e.status == 404:
                    self.db.register_coadd(coaddid, False)
                raise

            hdus = astropy.io.fits.open(io.BytesIO(fitsdata), uint=True)

            for i in range(len(hdus)):
                hdu = hdus[i]
                if isinstance(hdu, astropy.io.fits.CompImageHDU):
                    hdus[i] = astropy.io.fits.ImageHDU(data=hdu.data, header=hdu.header)

            write_fitsfile(hdus, cache_path)

        return hdus

    @staticmethod
    @contextlib.contextmanager
    def _lock_path(path: str) -> Generator[None, None, None]:
        """
        Mutex to prevent other processes from writing a file at `path`.

        Parameters
        ----------
        path
            Path to the file that this process is about to write.
        """
        lockpath = path + ".lock"
        dirname = os.path.dirname(os.path.abspath(lockpath))
        os.makedirs(dirname, exist_ok=True)

        with open(lockpath, "wb") as f:
            os.lockf(f.fileno(), os.F_LOCK, 0)
            try:
                yield
            finally:
                os.lockf(f.fileno(), os.F_ULOCK, 0)

        # It would be dangerous to remove the lock file if this method were
        # a general-purpose one, but it is safe in our use case...
        try:
            os.remove(lockpath)
        except Exception:
            pass


class Cutout:
    """
    This class holds a cut-out FITS file.

    Parameters
    ----------
    rects
        Rects of which to make the cutout.
    image
        Whether to include the image layer.
    mask
        Whether to include the mask layer.
    variance
        Whether to include the variance layer.
    """
    def __init__(
        self,
        rects: list[RectInPatch],
        image: bool,
        mask: bool,
        variance: bool,
    ) -> None:
        tract_beginx = min(rect.tract_beginx for rect in rects)
        tract_beginy = min(rect.tract_beginy for rect in rects)
        tract_endx = max(rect.tract_beginx + (rect.endx - rect.beginx) for rect in rects)
        tract_endy = max(rect.tract_beginy + (rect.endy - rect.beginy) for rect in rects)

        cutout_width = tract_endx - tract_beginx
        cutout_height = tract_endy - tract_beginy

        self.tract_beginx = tract_beginx
        self.tract_beginy = tract_beginy
        self.cutout_width  = cutout_width
        self.cutout_height = cutout_height
        self.image    = image
        self.mask     = mask
        self.variance = variance
        self.cutout:  astropy.io.fits.HDUList|None = None
        self.flags: set[tuple[int, str]] = set()

    def add(self, rect: RectInPatch, coadd: astropy.io.fits.HDUList) -> None:
        """
        Add a patch to the cutout.

        Parameters
        ----------
        rect
            Rectangle.
        coadd
            Coadd patch.
        """
        cutout = self.cutout
        if cutout is None:
            hdu0 = astropy.io.fits.PrimaryHDU(
                data=None,
                header=self._fix_primaryheader(coadd[0].header),
            )
            if self.image:
                hdu1 = astropy.io.fits.ImageHDU(
                    data=numpy.full(fill_value=numpy.nan, shape=(self.cutout_height, self.cutout_width), dtype=coadd[1].data.dtype),
                    header=self._fix_header(coadd[1].header),
                )
            else:
                hdu1 = astropy.io.fits.ImageHDU(data=None)

            if self.mask:
                hdu2 = astropy.io.fits.ImageHDU(
                    data=numpy.full(fill_value=0, shape=(self.cutout_height, self.cutout_width), dtype=coadd[2].data.dtype),
                    header=self._fix_header(coadd[2].header),
                )
                self.flags = Cutout._get_bitnames(hdu2.header)
            else:
                hdu2 = astropy.io.fits.ImageHDU(data=None)

            if self.variance:
                hdu3 = astropy.io.fits.ImageHDU(
                    data=numpy.full(fill_value=numpy.nan, shape=(self.cutout_height, self.cutout_width), dtype=coadd[3].data.dtype),
                    header=self._fix_header(coadd[3].header),
                )
            else:
                hdu3 = astropy.io.fits.ImageHDU(data=None)

            cutout = self.cutout = astropy.io.fits.HDUList([hdu0, hdu1, hdu2, hdu3])

        beginx = rect.tract_beginx - self.tract_beginx
        beginy = rect.tract_beginy - self.tract_beginy
        endx = beginx + (rect.endx - rect.beginx)
        endy = beginy + (rect.endy - rect.beginy)
        fluxmag0 = Cutout._get_fluxmag0(coadd)

        if self.image:
            cutout[1].data[beginy:endy, beginx:endx] = self._fix_magzero(
                coadd[1].data[rect.beginy:rect.endy, rect.beginx:rect.endx],
                fluxmag0,
                square=False,
            )
        if self.mask:
            cutout[2].data[beginy:endy, beginx:endx] = self._fix_bitorder(
                coadd[2].data[rect.beginy:rect.endy, rect.beginx:rect.endx],
                coadd[2].header,
            )
        if self.variance:
            cutout[3].data[beginy:endy, beginx:endx] = self._fix_magzero(
                coadd[3].data[rect.beginy:rect.endy, rect.beginx:rect.endx],
                fluxmag0,
                square=True,
            )

    def get_image(self) -> astropy.io.fits.HDUList:
        """
        Get the cut-out image.

        Returns
        -------
        hdus
            Cut-out image in a FITS file.
        """
        return self.cutout

    def _fix_bitorder(self, data: numpy.ndarray, header: astropy.io.fits.Header) -> numpy.ndarray:
        """
        Fix the order of mask bits.

        A mask bit in a coadd patch may have a meaning different from the
        same mask bit in another coadd patch. This function rearranges the
        bits of `data` to adjust the bit order.

        Parameters
        ----------
        data
            Mask layer.
        header
            Header of the mask layer.

        Returns
        -------
        data
            Fixed mask layer.
        """
        oldflags = Cutout._get_bitnames(header)
        if oldflags <= self.flags:
            return data
        if self.flags <= oldflags:
            cutoutheader = self.cutout[2].header
            for pos, name in oldflags - self.flags:
                cutoutheader[name] = (pos, header.comments[name])
            self.flags = oldflags
            return data

        flagnames = set(name for pos, name in self.flags)
        maxpos = max((pos for pos, name in self.flags), default=-1)
        cutoutheader = self.cutout[2].header
        for pos, name in oldflags:
            if name not in flagnames:
                maxpos += 1
                cutoutheader[name] = (maxpos, header.comments[name])
                self.flags.add((maxpos, name))

        newflagpos = {name: pos for pos, name in self.flags}
        newdata = numpy.zeros_like(data)

        for pos, name in oldflags:
            plane = data & (1 << pos)
            newpos = newflagpos[name]
            if pos < newpos:
                plane <<= (newpos - pos)
            elif newpos < pos:
                plane >>= (pos - newpos)
            newdata |= plane

        return newdata

    def _fix_header(self, header: astropy.io.fits.Header) -> astropy.io.fits.Header:
        """
        Fix the FITS header of image, mask, and variance layers.

        This function modifies WCS.

        Parameters
        ----------
        header
            FITS header.

        Returns
        -------
        header
            Fixed FITS header.
        """
        header = astropy.io.fits.Header(header, copy=True)
        header["CRPIX1"] = header["CRPIX1"] + header["CRVAL1A"] - self.tract_beginx
        header["CRPIX2"] = header["CRPIX2"] + header["CRVAL2A"] - self.tract_beginy
        header["CRVAL1A"] = self.tract_beginx
        header["CRVAL2A"] = self.tract_beginy
        header["LTV1"] = -self.tract_beginx
        header["LTV2"] = -self.tract_beginy
        return header

    def _fix_magzero(self, data: numpy.ndarray, fluxmag0: float, *, square: bool) -> numpy.ndarray:
        """
        Fix the magnitude zero-point.

        Though the magnitude zero-points of genuine coadd patches are always 27,
        those of warp patches vary. This function adjusts the magnitude
        zero-point to `target_fluxmag0` (global variable).

        Parameters
        ----------
        data
            Image or variance layer.
        fluxmag0
            Current magnitude zero-point of `data`.
        square
            If `data` is a variance layer, set this argument to True.

        Returns
        -------
        data
            Fixed data.
        """
        if fluxmag0 == target_fluxmag0:
            return data

        multiplier = numpy.empty(shape=(), dtype=data.dtype)
        if square:
            multiplier[...] = (target_fluxmag0 / fluxmag0)**2
        else:
            multiplier[...] = target_fluxmag0 / fluxmag0

        data *= multiplier
        return data

    def _fix_primaryheader(self, header: astropy.io.fits.Header) -> astropy.io.fits.Header:
        """
        Fix the header of the primary HDU.

        Parameters
        ----------
        header
            Header of the primary HDU.

        Returns
        -------
        header
            Fixed header.
        """
        header = astropy.io.fits.Header(header, copy=True)
        header["FLUXMAG0"] = target_fluxmag0
        return header

    @staticmethod
    def _get_bitnames(header: astropy.io.fits.Header) -> set[tuple[int, str]]:
        """
        Get the names of mask bits.

        Parameters
        ----------
        header
            Header of the mask HDU.

        Returns
        -------
        flags
            Set of (position, name).
        """
        return set(
            (value, key) for key, value in header.items()
            if key.startswith("MP_")
        )

    @staticmethod
    def _get_fluxmag0(hdus: astropy.io.fits.HDUList) -> float:
        """
        Get FLUXMAG0.

        FLUXMAG0 is such a value that the following equation holds:
            AB magnitude = 2.5 log(FLUXMAG0 / flux).

        `FLUXMAG0` was present in the header of the primary HDU in the old days,
        but it does not exist now. We must calculate it using the PhotoCalib
        object stored in the FITS file in the serialized form.

        Parameters
        ----------
        hdus
            FITS file.

        Returns
        -------
        fluxmag0
            FLUXMAG0.
        """
        header0 = hdus[0].header
        fluxmag0 = header0.get("FLUXMAG0")
        if fluxmag0 is not None:
            return fluxmag0

        reference_flux = 3630780547701.003

        ar_hdu_index = header0["AR_HDU"] - 1
        ar_hdu = hdus[ar_hdu_index]
        photocalib_id = header0.get("ARCHIVE_ID_PHOTOCALIB") or header0["PHOTOCALIB_ID"]
        photocalib_ar = ar_hdu.data[ar_hdu.data["id"] == photocalib_id][0]
        row0 = photocalib_ar["row0"]
        nrows = photocalib_ar["nrows"]
        photocalib_index = photocalib_ar["cat.archive"]
        if nrows != 1:
            raise RuntimeError("Unexpected version of PhotoCalib object")
        photocalib_hdu = hdus[ar_hdu_index + photocalib_index]
        photocalib = photocalib_hdu.data[row0]

        return reference_flux / float(photocalib["calibrationMean"])


@dataclasses.dataclass
class DegreeOrPixel:
    """
    Degrees or pixels.
    """
    ispixel: bool
    value: float

    def __str__(self) -> str:
        if self.ispixel:
            return f"{self.value}pix"
        else:
            return f"{self.value}"


class ImageCutter:
    """
    Image cutter.

    Parameters
    ----------
    cache_dir
        Cache directory.
    user
        Username. If None, it will be asked interactively.
    password
        Password. If None, it will be asked interactively.
    """
    skymap: SkyMap
    explorer: FileExplorer

    def __init__(
        self,
        cache_dir: str,
        user: str|None,
        password: str|None,
    ):
        urlopen = URLOpener(user, password)
        self.skymap = SkyMap()
        self.explorer = FileExplorer(urlopen, cache_dir)

    def cutout(
        self,
        ra       : float|None        ,
        dec      : float|None        ,
        sw       : DegreeOrPixel|None,
        sh       : DegreeOrPixel|None,
        band     : str|None          ,
        rerun    : str|None          ,
        tract    : int|None          ,
        image    : bool|None         ,
        mask     : bool|None         ,
        variance : bool|None         ,
        type     : ImageType|None    ,
    ) -> tuple[astropy.io.fits.HDUList, list[CoaddId]]:
        if (
            (ra    is None)
        or  (dec   is None)
        or  (sw    is None)
        or  (sh    is None)
        or  (band  is None)
        ):
            raise FatalRuntimeError("All of ra, dec, sw, sh, and filter are required.")

        if sw.ispixel != sh.ispixel:
            raise RuntimeError("sw and sh must both be pixels or both be angles.")

        rerun    = rerun    if rerun    is not None else default_rerun
        image    = image    if image    is not None else default_get_image
        mask     = mask     if mask     is not None else default_get_mask
        variance = variance if variance is not None else default_get_variance
        type     = type     if type     is not None else default_type

        if sw.ispixel:
            rects = self.skymap.find_tracts_containing_rect3(
                ra, dec, sw.value, sh.value, tractid=tract
            )
        else:
            rects = self.skymap.find_tracts_containing_rect2(
                ra, dec, sw.value, sh.value, tractid=tract
            )

        if not rects:
            raise RuntimeError("Rectanle not found.")

        for rect in rects:
            patchrects = self.skymap.split_rect_into_patches(rect)
            coaddids: list[CoaddId] = []
            ok = True
            for patchrect in patchrects:
                found = self.explorer.find_coadd(
                    CoaddId(
                        tractid   = patchrect.tractid  ,
                        patchid_x = patchrect.patchid_x,
                        patchid_y = patchrect.patchid_y,
                        band      = band               ,
                        rerun     = rerun              ,
                    )
                )
                if not found:
                    ok = False
                    break

                coaddids.append(found[0])

            if ok:
                break
        else:  # pertaining to "for rect in rects"
            raise RuntimeError("Rectanle not found in surveyed areas.")

        cutout = Cutout(patchrects, image, mask, variance)

        for patchrect, coaddid in zip(patchrects, coaddids):
            patchhdus = self.explorer.get_image(coaddid, type)
            cutout.add(patchrect, patchhdus)

        return cutout.get_image(), coaddids


def parse_rerun(s: str) -> str:
    """
    Interpret a string representing a rerun name.

    Parameters
    ----------
    s
        Rerun name.

    Returns
    -------
    rerun
        Rerun name.
    """
    lower = s.lower()
    if lower in available_reruns:
        return lower
    raise ValueError(f"Invalid rerun: {s}")


def parse_type(s: str) -> ImageType:
    """
    Interpret a string representing an image type.

    Parameters
    ----------
    s
        Image type.

    Returns
    -------
    type
        Image type.
    """
    lower = s.lower()
    if lower in ImageType.__args__:
        return lower
    raise ValueError(f"Invalid type: {s}")


def parse_tract_opt(s: str|int|None) -> int:
    """
    Interpret a string (etc) representing a tract.

    Parameters
    ----------
    s
        Tract.
        This argument may be `ANYTRACT`.

    Returns
    -------
    tract
        Tract in an integer.
    """
    if s is None:
        return ANYTRACT
    if isinstance(s, int):
        return s

    s = s.lower()
    if s == "any":
        return ANYTRACT
    return int(s)


def parse_bool(s: str|bool) -> bool:
    """
    Interpret a string (etc) representing a boolean value.

    Parameters
    ----------
    s
        A string (etc) representing a boolean value.

    Returns
    -------
    b
        True or False.
    """
    if isinstance(s, bool):
        return s

    return {
        "false": False,
        "f": False,
        "no": False,
        "n": False,
        "off": False,
        "0": False,
        "true": True,
        "t": True,
        "yes": True,
        "y": True,
        "on": True,
        "1": True,
    }[s.lower()]


def parse_longitude(s: str|float) -> float:
    """
    Interpret a longitude.

    Parameters
    ----------
    s
        A string representing a longitude,
        or a float value in degrees.

    Returns
    -------
    longitude
        Degrees.
    """
    type, value = _parse_angle(s)
    if type == "sex":
        return 15 * value
    elif type == "pix":
        raise ValueError(f"Longitude cannot be expressed in pixels: '{s}'")
    else:
        return value


def parse_latitude(s: str|float) -> float:
    """
    Interpret a latitude.

    Parameters
    ----------
    s
        A string representing a latitude,
        or a float value in degrees.

    Returns
    -------
    latitude
        Degrees.
    """
    type, value = _parse_angle(s)
    if type == "pix":
        raise ValueError(f"Latitude cannot be expressed in pixels: '{s}'")
    return value


def parse_degree_or_pixel(s: str|float) -> DegreeOrPixel:
    """
    Interpret an angle, which is in degrees by default.

    Parameters
    ----------
    s
        A string representing an angle,
        or a float value in degrees.
        It can also be like "10pix".

    Returns
    -------
    angle
        Degrees.
    """
    type, value = _parse_angle(s)
    if type == "pix":
        return DegreeOrPixel(ispixel=True, value=value)
    else:
        return DegreeOrPixel(ispixel=False, value=value)


def _parse_angle(s: str|float) -> tuple[str, float]:
    """
    Interpret an angle.

    Parameters
    ----------
    s
        A string representing an angle.

    Returns
    -------
    type
      - "bare"
        `s` did not have its unit.
        What `angle` means must be decided by the caller.
      - "sex"
        `s` was in "99:99:99.999". It may be hours or degrees.
        What `angle` means must be decided by the caller.
      - "deg"
        `angle` is in degrees.
      - "pix"
        `angle` is in pixels
    angle
        a float value
    """
    try:
        if isinstance(s, (float, int)):
            return "bare", float(s)

        s = re.sub(r"\s", "", s).lower()
        m = re.match(r"\A(.+)(deg|degrees?|amin|arcmin|arcminutes?|asec|arcsec|arcseconds?|rad|radians?)\Z", s)
        if m:
            value, unit = m.groups()
            return "deg", float(value) * _angle_units[unit]

        m = re.match(r"\A(.+)(?:pix|pixels?)\Z", s)
        if m:
            (value,) = m.groups()
            return "pix", float(value)

        m = re.match(r"\A([+\-]?)([0-9].*)d([0-9].*)m([0-9].*)s\Z", s)
        if m:
            sign_s, degrees, minutes, seconds = m.groups()
            sign = -1.0 if sign_s == "-" else 1.0
            return "deg", sign * (float(seconds) / 3600 + float(minutes) / 60 + float(degrees))

        m = re.match(r"\A([+\-]?)([0-9].*)h([0-9].*)m([0-9].*)s\Z", s)
        if m:
            sign_s, hours, minutes, seconds = m.groups()
            sign = -1.0 if sign_s == "-" else 1.0
            return "deg", 15.0 * sign * (float(seconds) / 3600 + float(minutes) / 60 + float(hours))

        m = re.match(r"\A([+\-]?)([0-9].*):([0-9].*):([0-9].*)\Z", s)
        if m:
            sign_s, degrees, minutes, seconds = m.groups()
            sign = -1.0 if sign_s == "-" else 1.0
            return "sex", sign * (float(seconds) / 3600 + float(minutes) / 60 + float(degrees))

        return "bare", float(s)

    except Exception:
        raise ValueError(f"Cannot interpret angle: '{s}'") from None


_angle_units = {
    "deg": 1.0,
    "degree": 1.0,
    "degrees": 1.0,
    "amin": 1.0 / 60,
    "arcmin": 1.0 / 60,
    "arcminute": 1.0 / 60,
    "arcminutes": 1.0 / 60,
    "asec": 1.0 / 3600,
    "arcsec": 1.0 / 3600,
    "arcsecond": 1.0 / 3600,
    "arcseconds": 1.0 / 3600,
    "rad": 180 / numpy.pi,
    "radian": 180 / numpy.pi,
    "radians": 180 / numpy.pi,
}


def parse_filter(s: str) -> str:
    """
    Interpret a filter name.

    Parameters
    ----------
    s
        A string representing a filter.
        This may be an alias of a filter name.
        (Like "g" for "HSC-G")

    Returns
    -------
    filter
        A filter name.
    """
    if s in _all_filters:
        return s

    for physicalname, info in _all_filters.items():
        if s in info["alias"]:
            return physicalname

    raise ValueError(f"filter '{s}' not found.")


_all_filters = dict([
    ("HSC-G", {"alias": {"W-S-G+", "g"}, "display": "g"}),
    ("HSC-R", {"alias": {"W-S-R+", "r"}, "display": "r"}),
    ("HSC-I", {"alias": {"W-S-I+", "i"}, "display": "i"}),
    ("HSC-Z", {"alias": {"W-S-Z+", "z"}, "display": "z"}),
    ("HSC-Y", {"alias": {"W-S-ZR", "y"}, "display": "y"}),
    ("IB0945", {"alias": {"I945"}, "display": "I945"}),
    ("NB0387", {"alias": {"N387"}, "display": "N387"}),
    ("NB0400", {"alias": {"N400"}, "display": "N400"}),
    ("NB0468", {"alias": {"N468"}, "display": "N468"}),
    ("NB0515", {"alias": {"N515"}, "display": "N515"}),
    ("NB0527", {"alias": {"N527"}, "display": "N527"}),
    ("NB0656", {"alias": {"N656"}, "display": "N656"}),
    ("NB0718", {"alias": {"N718"}, "display": "N718"}),
    ("NB0816", {"alias": {"N816"}, "display": "N816"}),
    ("NB0921", {"alias": {"N921"}, "display": "N921"}),
    ("NB0926", {"alias": {"N926"}, "display": "N926"}),
    ("NB0973", {"alias": {"N973"}, "display": "N973"}),
    ("NB1010", {"alias": {"N1010"}, "display": "N1010"}),
    ("ENG-R1", {"alias": {"109", "r1"}, "display": "r1"}),
    ("PH", {"alias": {"PH"}, "display": "PH"}),
    ("SH", {"alias": {"SH"}, "display": "SH"}),
    ("MegaCam-u" , {"alias": {"u2"}, "display": "MegaCam-u" }),
    ("MegaCam-uS", {"alias": {"u1"}, "display": "MegaCam-uS"}),
    ("VIRCAM-H"    , {"alias": {"Hvir", "hvir"}, "display": "VIRCAM-H"    }),
    ("VIRCAM-J"    , {"alias": {"Jvir", "jvir"}, "display": "VIRCAM-J"    }),
    ("VIRCAM-Ks"   , {"alias": {"Ksvir", "ksvir"}, "display": "VIRCAM-Ks"   }),
    ("VIRCAM-NB118", {"alias": {"NB118vir", "n118vir"}, "display": "VIRCAM-NB118"}),
    ("VIRCAM-Y"    , {"alias": {"Yvir", "yvir"}, "display": "VIRCAM-Y"    }),
    ("WFCAM-H", {"alias": {"Hwf", "hwf"}, "display": "WFCAM-H"}),
    ("WFCAM-J", {"alias": {"Jwf", "jwf"}, "display": "WFCAM-J"}),
    ("WFCAM-K", {"alias": {"Kwf", "kwf"}, "display": "WFCAM-K"}),
])


def read_list(file: IO[bytes], listtype: str|None) -> Generator[dict]:
    """
    Read a list row by row.

    Parameters
    ----------
    file
        File object.
    listtype
        File type. One of "auto" (=None), "txt", "csv".
        By default, the file type is guessed
        from the extension part of the file name.

    Yields
    -------
    row
        Map of column name to field value.
    """
    if (not listtype) or listtype == "auto":
        name = getattr(file, "name", "(file name not available)")
        _, ext = os.path.splitext(name)
        listtype = ext.lstrip(".").lower() or "txt"

    if listtype == "txt":
        return read_list_from_txt(file)
    if listtype == "csv":
        return read_list_from_csv(file)

    raise ValueError(f"Invalid file listtype: {listtype}")


_fieldparsers = {
    "ra"       : parse_longitude      ,
    "dec"      : parse_latitude       ,
    "sw"       : parse_degree_or_pixel,
    "sh"       : parse_degree_or_pixel,
    "filter"   : parse_filter         ,
    "rerun"    : parse_rerun          ,
    "tract"    : parse_tract_opt      ,
    "image"    : parse_bool           ,
    "mask"     : parse_bool           ,
    "variance" : parse_bool           ,
    "type"     : parse_type           ,
    "name"     : str                  ,
}


def read_list_from_txt(file: IO[bytes]) -> Generator[dict]:
    """
    Read a list from a space-separated volume, row by row.
    The first line must contain column names.

    Parameters
    ----------
    file
        File object.

    Yields
    -------
    row
        Map of column name to field value.
    """
    f = io.TextIOWrapper(file, encoding="utf-8")

    fieldnames = re.sub(r"^#\??\s*", "", f.readline().strip().lower()).split()
    validfields = [(i, field) for i, field in enumerate(fieldnames) if field in _fieldparsers]
    if not validfields:
        raise RuntimeError("No column has a valid name in the list.")

    for lineno, line in enumerate(f, start=2):
        row = line.strip().split()
        if len(row) != len(fieldnames):
            raise RuntimeError(f"line {lineno}: number of fields ({len(row)}) does not agree with what is expected ({len(fieldnames)})")
        parsed_row = {"lineno": lineno}
        parsed_row.update((field, _fieldparsers[field](row[i])) for i, field in validfields)
        if "filter" in parsed_row:
            parsed_row["band"] = parsed_row.pop("filter")
        yield parsed_row


def read_list_from_csv(file: IO[bytes]) -> Generator[dict]:
    """
    Read a list from a comma-separated volume, row by row.
    The first line must contain column names.

    Parameters
    ----------
    file
        File object.

    Yields
    -------
    row
        Map of column name to field value.
    """
    reader = csv.reader(io.TextIOWrapper(file, encoding="utf-8", newline=""))

    fieldnames = next(reader)
    if len(fieldnames) > 0:
        fieldnames[0] = re.sub(r"^#\??\s*", "", fieldnames[0].strip())
    fieldnames = [field.strip().lower() for field in fieldnames]

    validfields = [(i, field) for i, field in enumerate(fieldnames) if field in _fieldparsers]
    if not validfields:
        raise RuntimeError("No column has a valid name in the list.")

    for lineno, row in enumerate(reader, start=2):
        if len(row) != len(fieldnames):
            raise RuntimeError(f"line {lineno}: number of fields ({len(row)}) does not agree with what is expected ({len(fieldnames)})")
        parsed_row = {"lineno": lineno}
        parsed_row.update((field, _fieldparsers[field](row[i])) for i, field in validfields)
        if "filter" in parsed_row:
            parsed_row["band"] = parsed_row.pop("filter")
        yield parsed_row


@contextlib.contextmanager
def open_inputfile(file: str|IO) -> Generator[IO[bytes], None, None]:
    """
    Open a file with "rb" mode.

    If `file` is a text file object, `file.buffer` will be returned.

    Parameters
    ----------
    file
        A file path or a file object.

    Returns
    -------
    contextmanager
        Context manager.
        When the context is exitted,
        the file is closed if the file has been opened by this function.
        Otherwise, the file is kept open.
    """
    if hasattr(file, "read"):
        # This is already a file object
        yield cast(IO[bytes], getattr(file, "buffer", file))
    else:
        file = cast(str, file)
        f = open(file, "rb")
        try:
            yield f
        finally:
            f.close()


class GetCutoutApp:
    imagecutter: ImageCutter
    args: argparse.Namespace

    def __init__(self) -> None:
        parser = argparse.ArgumentParser(
            fromfile_prefix_chars="@",
            description="""
            This program performs FITS cutout locally.
            """,
        )
        parser.add_argument(
            "--cache-dir",
            metavar="DIR",
            help="""
            Path to directory to store file cache. There should be 1PB of free space.
            """,
        )
        parser.add_argument(
            "--ra",
            metavar="DEGREES",
            type=parse_longitude,
            help="""
            R.A.2000.
            """
        )
        parser.add_argument(
            "--dec",
            metavar="DEGREES",
            type=parse_latitude,
            help="""
            Dec.2000.
            """
        )
        parser.add_argument(
            "--sw",
            metavar="DEGREES",
            type=parse_degree_or_pixel,
            help="""
            Semi-width in R.A. direction.
            """
        )
        parser.add_argument(
            "--sh",
            metavar="DEGREES",
            type=parse_degree_or_pixel,
            help="""
            Semi-height in Dec. direction.
            """
        )
        parser.add_argument(
            "--filter",
            type=parse_filter,
            help="""
            Filter name.
            """
        )
        parser.add_argument(
            "--rerun",
            choices=available_reruns,
            default=default_rerun,
            help="""
            Rerun name.
            """
        )
        parser.add_argument(
            "--tract",
            type=parse_tract_opt,
            help="""
            Tract number.
            """
        )
        parser.add_argument(
            "--image",
            metavar="BOOL",
            type=parse_bool,
            default=default_get_image,
            help=f"""
            Get the image layer. (Default: {default_get_image})
            """
        )
        parser.add_argument(
            "--mask",
            metavar="BOOL",
            type=parse_bool,
            default=default_get_mask,
            help=f"""
            Get the mask layer. (Default: {default_get_mask})
            """
        )
        parser.add_argument(
            "--variance",
            metavar="BOOL",
            type=parse_bool,
            default=default_get_variance,
            help=f"""
            Get the variance layer. (Default: {default_get_variance})
            """
        )
        parser.add_argument(
            "--type",
            choices=list(ImageType.__args__),
            default=default_type,
            help="""
            Data type.
            """
        )
        parser.add_argument(
            "--name",
            type=str,
            default=default_name,
            help=f"""
            Output name. (python's format string; default: "{default_name}")
            """
        )
        parser.add_argument(
            "--list",
            metavar="PATH",
            type=str,
            help="""
            Path to a coordinate list.
            If this list is given, the other command-line arguments are optional.
            Missing fields in the list will default
            to the values given in the command-line.
            """
        )
        parser.add_argument(
            "--listtype",
            choices=["auto", "txt", "csv"],
            default="auto",
            help="""
            How to interpret the argument of --list.
            "auto" (default): Follow the extension of the file name. /
            "txt": Fields are separated by one or more spaces. /
            "csv": Comma-separated volume.
            """
        )
        parser.add_argument(
            "--user",
            type=str,
            help="""
            User account.
            """
        )
        parser.add_argument(
            "--password",
            type=str,
            help="""
            Password.
            If you specify --password, your password is disclosed to everybody
            on the computer you use.
            Use of --password-env is recommended instead,
            especially when this script is run on a shared-use computer.
            """
        )
        parser.add_argument(
            "--password-env",
            metavar="ENV",
            type=str,
            default="HSC_SSP_CAS_PASSWORD",
            help="""
            Name of the environment variable from which to read password.
            Use `read -s HSC_SSP_CAS_PASSWORD` to put your password into
            $HSC_SSP_CAS_PASSWORD.
            """
        )

        args = parser.parse_args()

        if not args.password:
            args.password = os.environ.get(args.password_env)

        if not args.cache_dir:
            args.cache_dir = os.path.dirname(os.path.abspath(__file__))

        self.imagecutter = ImageCutter(args.cache_dir, args.user, args.password)
        self.args = args

    def run(self) -> None:
        args = self.args
        if args.list:
            self._run_multi()
        else:
            self._run_single()

    def _run_multi(self) -> None:
        default_kwargs = {
            "ra"       : self.args.ra      ,
            "dec"      : self.args.dec     ,
            "sw"       : self.args.sw      ,
            "sh"       : self.args.sh      ,
            "band"     : self.args.filter  ,
            "rerun"    : self.args.rerun   ,
            "tract"    : self.args.tract   ,
            "image"    : self.args.image   ,
            "mask"     : self.args.mask    ,
            "variance" : self.args.variance,
            "type"     : self.args.type    ,
            "name"     : self.args.name    ,
        }
        with open_inputfile(sys.stdin if self.args.list == "-" else self.args.list) as f:
            for row in read_list(f, self.args.listtype):
                kwargs = default_kwargs.copy()
                kwargs.update(row)
                name = kwargs.pop("name")
                lineno = kwargs.pop("lineno")
                try:
                    hdus, coaddids = self.imagecutter.cutout(**kwargs)
                    kwargs["tract"] = coaddids[0].tractid
                    name = name.format(lineno=lineno, filter=kwargs["band"], **kwargs)
                    if not name.endswith(".fits"):
                        name += ".fits"
                    write_fitsfile(hdus, name)
                except FatalRuntimeError:
                    raise
                except Exception:
                    exc = traceback.format_exc()
                    print(f"At line {lineno} {kwargs}\n{exc}\n", end="")

    def _run_single(self) -> None:
        kwargs = {
            "ra"       : self.args.ra      ,
            "dec"      : self.args.dec     ,
            "sw"       : self.args.sw      ,
            "sh"       : self.args.sh      ,
            "band"     : self.args.filter  ,
            "rerun"    : self.args.rerun   ,
            "tract"    : self.args.tract   ,
            "image"    : self.args.image   ,
            "mask"     : self.args.mask    ,
            "variance" : self.args.variance,
            "type"     : self.args.type    ,
        }
        hdus, coaddids = self.imagecutter.cutout(**kwargs)
        kwargs["tract"] = coaddids[0].tractid
        name = self.args.name.format(lineno=1, filter=kwargs["band"], **kwargs)
        if not name.endswith(".fits"):
            name += ".fits"
        write_fitsfile(hdus, name)


def main() -> None:
    GetCutoutApp().run()


if __name__ == "__main__":
    main()
