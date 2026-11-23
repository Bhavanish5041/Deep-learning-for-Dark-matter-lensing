# Local cutout tool

This program download FITS files from the website of HSC data release,
and cut them locally.

There may be bugs in it. Please use it with care.

## Requirements

  - python >= 3.13
  - astropy
  - numpy

## Usage

Example 1:

```
python3 getcutout.py --ra=222.222 --dec=44.444 --sw=0.5arcmin --sh=0.5arcmin --filter=i --name="cutout-{filter}"
```

Example 2:

```
python3 getcutout.py --ra=222.222 --dec=44.444 --sw=100pix --sh=100pix --filter=i --name="cutout-{filter}"
```

As "example 2" implies, semi-width and semi-height can be specified in pixels.
This feature is not available in the online cutout service.

## Use coordinate list

Because it takes some time for this program to start up,
you should not start it for every rectangle to cut out.
Instead, you can feed a coordinate list that is in nearly the same format as
https://hsc-release.mtk.nao.ac.jp/das_cutout/pdr3/manual.html#list-to-upload

There are a few differences:

  - There must not appear comments
    except for the mandatory one at the first line.

  - There may be columns with unrecognised names,
    which are silently ignored.

  - It is not allowed to specify a rectangle by its four corners.

  - Values of `sw` ("semi-width") and `sh` ("semi-height") can be in pixels
    (Write `100pix` etc.)

It is permissible for the coordinate list to contain only coordinates.
For example:

```
#? ra      dec
222.222  44.444
222.223  44.445
222.224  44.446
```

In this case, you have to specify other fields via the command line:

```
python3 getcutout.py \
    --sw=5arcsec --sh=5arcsec --filter=g \
    --image=true --variance=true --mask=true \
    --name="cutout_{tract}_{ra}_{dec}_{filter}" \
    --list=coordlist.txt # <- the name of the above list
```

## Stop asking a password

To stop the script asking your password, put the password
into an environment variable. (Default: `HSC_SSP_CAS_PASSWORD`)

```
read -s HSC_SSP_CAS_PASSWORD
export HSC_SSP_CAS_PASSWORD
```

Then, run the script with `--user` option:

```
python3 getcutout.py \
    --ra=222.222 --dec=44.444 --sw=0.5arcmin --sh=0.5arcmin \
    --name="cutout-{filter}" \
    --user=USERNAME
```

If you are using your own personal laptop or desktop,
you may pass your password through `--password` option.
But you must never do so
if there are other persons using the same computer.
Remember that other persons can see your command lines
with, for example, `top` command.
(If it is GNU's `top`, press `C` key to see others' command lines).

## Note

### Behavioral difference from the online cutout service

The behavior of this program is slightly different from the online cutout service,
especially when the cut-out rectangle is large. They use different algorithms to
determine actual pixels to cut out. The one used by this program is more
deterministic than the one used by the online cutout service.
(The online cutout service is so old that we might possibly be permitted
to update it incompatibly with the past...)

### _skymap.dat

This program makes `_skymap.dat` next to the python script at the first time
it is executed. `_skymap.dat` is a cache file. You can delete it. It is not
a portable file---do not copy it to another computer with a different CPU
architecture.

### cache.db

This program makes `cache.db` (sqlite file). You can delete it with no harm.

It contains information whether or not coadd patches exist in the server.
It prevents the program from sending HEAD requests to the server every time.
If you delete `cache.db`, the program will again send HEAD requests to the
server to confirm that files absent from the cache directory are indeed absent
from the server. You can delete `cache.db` to force the program to rebuild it.

### Cache directory

FITS files stored by this program in the cache directory are "logically" the
same as the corresponding files in the file server, but the former ones are
uncompressed, unlike the latter ones. Cache files' being pre-decompressed makes
the program run 10-1000x faster. You are not forbidden to download the FITS
files in advance using a downloader like wget, but you should decompress them.
Otherwise, this program would run very slowly.
