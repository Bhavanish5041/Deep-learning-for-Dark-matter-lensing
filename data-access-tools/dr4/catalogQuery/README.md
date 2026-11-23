# Command Line Tool for Catalog Query

This script makes a query to the HSC SSP database.

```
usage: hscSspQuery3.py [-h] --user USER --release-version
                       {dr4-citus,dr4,dr3,dr3-citus,dr2,dr1,dr_early}
                       [--delete-job]
                       [--format {csv,csv.gz,sqlite3,fits,numpygres-fits,fast-fits}]
                       [--nomail] [--password-env PASSWORD_ENV] [--preview]
                       [--skip-syntax-check] [--api-url API_URL]
                       sql-file

positional arguments:
  sql-file              SQL file

options:
  -h, --help            show this help message and exit
  --user USER, -u USER  specify your STARS account (default: None)
  --release-version {dr4-citus,dr4,dr3,dr3-citus,dr2,dr1,dr_early}, -r {dr4-citus,dr4,dr3,dr3-citus,dr2,dr1,dr_early}
                        specify release version (default: None)
  --delete-job, -D      delete the job you submitted after your downloading
                        (default: False)
  --format {csv,csv.gz,sqlite3,fits,numpygres-fits,fast-fits}, -f {csv,csv.gz,sqlite3,fits,numpygres-fits,fast-fits}
                        specify output format (default: csv)
  --nomail, -M          suppress email notice (default: False)
  --password-env PASSWORD_ENV
                        specify the environment variable that has STARS
                        password as its content (default:
                        HSC_SSP_CAS_PASSWORD)
  --preview, -p         quick mode (short timeout) (default: False)
  --skip-syntax-check, -S
                        skip syntax check (default: False)
  --api-url API_URL     for developers (default: https://hscdata.mtk.nao.ac.jp
                        /datasearch/api/catalog_jobs/)
```