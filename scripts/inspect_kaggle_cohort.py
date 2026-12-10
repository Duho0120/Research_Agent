"""Download and inspect the six explicitly requested pilot datasets; never submit."""
from __future__ import annotations
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_agent.paths import project_root

SLUGS = ['ts-forecasting','playground-series-s6e1','playground-series-s6e4',
         'playground-series-s5e5','playground-series-s5e10','playground-series-s5e11']


def main():
    import pandas as pd
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi()
    api.authenticate()
    root=project_root()/'runtime'/'cohort_onboarding'
    for slug in SLUGS:
        folder=root/slug
        folder.mkdir(parents=True,exist_ok=True)
        try:
            print(json.dumps({'competition':slug,'phase':'downloading'}),flush=True)
            api.competition_download_files(slug,path=str(folder),quiet=True)
            for archive_path in folder.glob('*.zip'):
                with zipfile.ZipFile(archive_path) as archive:
                    for member in archive.infolist():
                        if member.is_dir():
                            continue
                        destination=(folder/member.filename).resolve()
                        if not destination.is_relative_to(folder.resolve()):
                            raise ValueError('Archive path escapes dataset directory')
                        if not destination.exists():
                            archive.extract(member,folder)
            files=[]
            for path in sorted(folder.rglob('*')):
                if path.suffix=='.csv':
                    sample=pd.read_csv(path,nrows=500)
                    files.append({'name':str(path.relative_to(folder)),'bytes':path.stat().st_size,
                                  'columns':list(sample.columns),'dtypes':{key:str(value) for key,value in sample.dtypes.items()}})
                elif path.suffix=='.parquet':
                    import pyarrow.parquet as pq
                    parquet=pq.ParquetFile(path)
                    sample=next(parquet.iter_batches(batch_size=500)).to_pandas()
                    files.append({'name':str(path.relative_to(folder)),'bytes':path.stat().st_size,
                                  'rows':parquet.metadata.num_rows,'columns':list(sample.columns),
                                  'dtypes':{key:str(value) for key,value in sample.dtypes.items()}})
            result={'competition':slug,'status':'downloaded','files':files}
            (folder/'inspection.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
            print(json.dumps(result),flush=True)
        except Exception as error:
            print(json.dumps({'competition':slug,'status':'blocked','error_type':type(error).__name__}),flush=True)


if __name__=='__main__':
    main()
