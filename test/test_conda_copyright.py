"""Copyright supplementation cannot replace verified Conda license evidence."""
import asyncio
from copy import deepcopy
from io import BytesIO
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from unittest.mock import AsyncMock
import zipfile

import aiohttp
import httpx
import pandas as pd
import pytest

from core import archive_utils as archives
from core import conda_utils as c
from core import purl_fallback
from core import utils

PAGE='https://anaconda.org/bioconda/demo/files'
RELEASE='https://api.anaconda.org/release/bioconda/demo/1.0'
NOTICE='Copyright (c) 2018 Upstream Authors'
OTHER_NOTICE='Copyright 2021 Additional Authors'


def distribution(build='h123_0',conda=False,subdir='linux-64'):
    suffix='.conda' if conda else '.tar.bz2'
    return dict(version='1.0',basename=f'{subdir}/demo-1.0-{build}{suffix}',owner='bioconda',
                distribution_type='conda',labels=['main'],
                attrs=dict(license='GPL-3.0-only',build=build,subdir=subdir))


def archive_file(tmp_path,build,*,issue='none',notice=NOTICE,extra=None):
    attrs=build['attrs']
    index=dict(name='demo',version='1.0',build=attrs['build'],license='BSD-3-Clause')
    if issue.startswith('wrong_'):
        index[{'wrong_name':'name','wrong_version':'version','wrong_build':'build','wrong_subdir':'subdir'}[issue]]='foreign'
    files={'info/index.json':json.dumps(index),
           'info/licenses/LICENSE':f'BSD-3-Clause\n{notice}\n',
           # Dependency/payload files must not become main-package evidence.
           'share/dependency/LICENSE':'Copyright 1999 Foreign Dependency'}
    if issue=='missing_notice':files['info/licenses/LICENSE']='BSD-3-Clause'
    if issue=='missing_index':del files['info/index.json']
    if issue=='bad_index':files['info/index.json']='not json'
    files.update(extra or {})
    path=tmp_path/build['basename'].replace('/','_')
    if build['basename'].endswith('.conda'):
        import zstandard
        stream=BytesIO()
        with tarfile.open(fileobj=stream,mode='w') as tar:
            for name,value in files.items():
                if not name.startswith('info/'):continue
                data=value.encode();member=tarfile.TarInfo(name);member.size=len(data)
                tar.addfile(member,BytesIO(data))
        with zipfile.ZipFile(path,'w') as container:
            container.writestr('info-demo.tar.zst',zstandard.ZstdCompressor().compress(stream.getvalue()))
            container.writestr('pkg-demo.tar.zst',b'Intentionally invalid payload; it must not be extracted')
    else:
        with tarfile.open(path,'w:bz2') as tar:
            for name,value in files.items():
                data=value.encode();member=tarfile.TarInfo(name);member.size=len(data)
                tar.addfile(member,BytesIO(data))
    if issue=='corrupt_archive':path.write_bytes(b'not an archive')
    build['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    if issue=='checksum':build['sha256']='0'*64
    return path


@pytest.fixture
def setup(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('Unexpected external audit/network call')
    monkeypatch.setattr(aiohttp.ClientSession,'_request',forbidden)
    monkeypatch.setattr(httpx,'AsyncClient',forbidden)
    monkeypatch.setattr(c,'_archive_fallback',AsyncMock(side_effect=forbidden))
    monkeypatch.setattr(c,'analyze_extracted_directory',AsyncMock(side_effect=forbidden))
    monkeypatch.setattr(archives,'analyze_extracted_directory',AsyncMock(side_effect=forbidden))
    model=AsyncMock(return_value=dict(licenses=['GPL-3.0-only'],spdx_expression='GPL-3.0-only'))
    monkeypatch.setattr(c,'analyze_license_content_async',model)
    # Exercise the original copyright function; mock only the model transport.
    async def copyright_model(task,prompt,**kwargs):
        content=kwargs['context']['content']
        notices = [value for value in (NOTICE, OTHER_NOTICE) if value in content]
        if utils.copyright_scope.enabled():
            assert task == 'copyright_scope'
            return json.dumps(dict(project=notices, additional=[]))
        assert task == 'copyright_analysis'
        return '; '.join(notices) or 'None'
    llm=AsyncMock(side_effect=copyright_model)
    monkeypatch.setattr(utils,'complete_async',llm)
    return model,llm


def serve(monkeypatch,builds,*,versions=None,latest='1.0'):
    async def fetch(session,url):
        if url=='https://api.anaconda.org/package/bioconda/demo':
            return dict(name='demo',full_name='bioconda/demo',versions=versions or ['1.0'],latest_version=latest,
                        home='https://github.com/foreign/repository',license='Unrelated latest homepage license')
        assert url==RELEASE
        return dict(distributions=deepcopy(builds))
    fetcher=AsyncMock(side_effect=fetch)
    monkeypatch.setattr(c,'_fetch_json',fetcher)
    return fetcher


def downloads(monkeypatch,paths,*,issue='none'):
    destinations=[]
    async def download(url,dest_path,log_queue=None):
        destinations.append(Path(dest_path))
        if issue=='http':raise aiohttp.ClientError('404')
        if issue=='timeout':raise TimeoutError('timed out')
        shutil.copyfile(paths[url],dest_path)
    downloader=AsyncMock(side_effect=download)
    monkeypatch.setattr(archives,'download_archive_with_progress',downloader)
    return downloader,destinations


def assert_api_result(result):
    assert result['status']=='success' and result['error'] is None
    assert result['license_type']==result['license_file_license']=='GPL-3.0-only'
    assert result['license_files']==result['repo_url']==RELEASE
    assert result['resolved_version']=='1.0' and result['used_default_branch'] is False
    assert result['metadata_licenses']=='GPL-3.0-only'
    assert result['license_text']=='Conda package: bioconda/demo\nVersion: 1.0\nLicense: GPL-3.0-only'
    assert 'BSD' not in result['license_determination_reason']


@pytest.mark.asyncio
@pytest.mark.parametrize('conda',[False,True])
@pytest.mark.parametrize('issue',['none','http','timeout','checksum','wrong_name','wrong_version',
                                  'wrong_build','wrong_subdir','missing_index','bad_index','corrupt_archive',
                                  'missing_notice','model_none','model_error'])
async def test_package_copyright_never_replaces_api_license_or_enters_fallback(setup,monkeypatch,tmp_path,conda,issue):
    model,llm=setup
    build=distribution(conda=conda)
    path=archive_file(tmp_path,build,issue=issue)
    url='https://conda.anaconda.org/bioconda/'+build['basename']
    fetch=serve(monkeypatch,[build]);download,destinations=downloads(monkeypatch,{url:path},issue=issue)
    if issue=='model_none':llm.side_effect=None;llm.return_value='None'
    if issue=='model_error':llm.side_effect=RuntimeError('model unavailable')
    # Pinned archive input catches the old exception-handler fallback as well.
    result=await c.process_conda_package(url,'1.0','Display Name')
    assert_api_result(result)
    assert result['input_url']==url and result['input_version']=='1.0'
    if issue=='none':
        assert result['copyright_notice']==NOTICE
        assert NOTICE in llm.await_args.kwargs['context']['content']
        assert 'Foreign Dependency' not in llm.await_args.kwargs['context']['content']
    else:
        assert result['copyright_notice'].endswith('demo original author and authors')
    assert fetch.await_count==2
    model.assert_awaited_once();llm.assert_awaited_once();download.assert_awaited_once()
    c._archive_fallback.assert_not_awaited()
    c.analyze_extracted_directory.assert_not_awaited()
    assert all(not path.parent.exists() for path in destinations)


@pytest.mark.asyncio
@pytest.mark.parametrize('location',['info/licenses/unusual-name.txt','info/COPYRIGHT','info/NOTICE',
                                    'info/README.md','info/about.json','COPYRIGHT','README.md'])
async def test_copyright_does_not_require_another_recognizable_license(setup,monkeypatch,tmp_path,location):
    _,llm=setup
    build=distribution()
    path=archive_file(tmp_path,build,issue='missing_notice',extra={location:NOTICE})
    url='https://conda.anaconda.org/bioconda/'+build['basename']
    serve(monkeypatch,[build]);downloads(monkeypatch,{url:path})
    result=await c.process_conda_package(PAGE,'1.0')
    assert_api_result(result)
    assert result['copyright_notice']==NOTICE
    assert location in llm.await_args.kwargs['context']['content']


@pytest.mark.asyncio
@pytest.mark.parametrize('unavailable',[False,True])
async def test_all_builds_are_read_with_deduplicated_evidence_and_partial_failure_isolated(setup,monkeypatch,tmp_path,unavailable):
    _,llm=setup
    builds=[distribution(),distribution('h456_1',True),distribution('h789_0',subdir='osx-64')]
    paths={}
    for index,build in enumerate(builds):
        paths['https://conda.anaconda.org/bioconda/'+build['basename']]=archive_file(tmp_path,build,notice=OTHER_NOTICE if index==2 else NOTICE)
    serve(monkeypatch,builds+[deepcopy(builds[0])])
    download,_=downloads(monkeypatch,paths)
    original=download.side_effect
    async def partial(url,*args,**kwargs):
        if unavailable and 'osx-64' in url:raise TimeoutError('one build unavailable')
        await original(url,*args,**kwargs)
    download.side_effect=partial
    result=await c.process_conda_package(PAGE,'1.0')
    assert_api_result(result)
    assert download.await_count==3
    assert set(call.args[0] for call in download.await_args_list)==set(paths)
    assert result['copyright_notice']==(NOTICE if unavailable else NOTICE+'; '+OTHER_NOTICE)
    content=llm.await_args.kwargs['context']['content']
    assert content.count(NOTICE)==1
    sources=result['license_analysis']['conda_copyright_sources']
    assert len(sources)==3
    assert [source['status'] for source in sources]==['read','read','unavailable' if unavailable else 'read']


@pytest.mark.asyncio
async def test_pinned_build_and_label_never_download_other_builds(setup,monkeypatch,tmp_path):
    build=distribution();build['labels']=['old']
    other=distribution('other_0',subdir='osx-64')
    path=archive_file(tmp_path,build)
    url='https://conda.anaconda.org/bioconda/label/old/'+build['basename']
    serve(monkeypatch,[build,other]);download,_=downloads(monkeypatch,{url:path})
    result=await c.process_conda_package(url,'1.0')
    assert_api_result(result)
    assert result['copyright_notice']==NOTICE
    assert download.await_args.args[0]==url
    download.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('requested',[None,'default','latest','9.9'])
async def test_copyright_uses_resolved_version_without_changing_existing_version_semantics(setup,monkeypatch,tmp_path,requested):
    build=distribution();path=archive_file(tmp_path,build)
    url='https://conda.anaconda.org/bioconda/'+build['basename']
    serve(monkeypatch,[build]);download,_=downloads(monkeypatch,{url:path})
    result=await c.process_conda_package(PAGE,requested)
    assert_api_result(result)
    assert result['input_version']==requested and result['copyright_notice']==NOTICE
    assert download.await_args.args[0]==url
    if requested=='9.9':assert 'requested version 9.9 unavailable' in result['license_determination_reason']


@pytest.mark.asyncio
@pytest.mark.parametrize('failure',['unexpected_supplement','copyright_exception'])
async def test_unexpected_copyright_exception_cannot_trigger_pinned_license_fallback(setup,monkeypatch,failure):
    build=distribution();serve(monkeypatch,[build])
    if failure=='unexpected_supplement':
        monkeypatch.setattr(c,'_supplement_copyright',AsyncMock(side_effect=RuntimeError('unexpected')))
    else:
        monkeypatch.setattr(c,'process_direct_archive_url',AsyncMock(return_value=None))
        monkeypatch.setattr(c,'construct_copyright_notice_async',AsyncMock(side_effect=RuntimeError('unexpected')))
    result=await c.process_conda_package('https://conda.anaconda.org/bioconda/'+build['basename'],'1.0')
    assert_api_result(result)
    assert result['copyright_notice'] is None
    c._archive_fallback.assert_not_awaited()


@pytest.mark.asyncio
async def test_archive_result_fields_cannot_leak_into_api_result(setup,monkeypatch):
    serve(monkeypatch,[distribution()])
    archive=AsyncMock(return_value=dict(status='error',error='poison',license_type='MIT',resolved_version='9.9',
                                      repo_url='https://github.com/foreign/repo',license_files='https://evil.invalid/download',
                                      copyright_evidence=[dict(path='info/licenses/LICENSE',content=NOTICE)]))
    monkeypatch.setattr(c,'process_direct_archive_url',archive)
    result=await c.process_conda_package(PAGE,'1.0')
    assert_api_result(result)
    assert result['copyright_notice']==NOTICE


@pytest.mark.asyncio
async def test_build_download_concurrency_is_bounded(setup,monkeypatch):
    builds=[distribution(f'h{index}_0') for index in range(8)]
    serve(monkeypatch,builds)
    active=peak=0
    async def read(*args,**kwargs):
        nonlocal active,peak
        active+=1;peak=max(active,peak)
        await asyncio.sleep(0)
        active-=1
        return {'copyright_evidence':[dict(path='info/licenses/LICENSE',content=NOTICE)]}
    reader=AsyncMock(side_effect=read)
    monkeypatch.setattr(c,'process_direct_archive_url',reader)
    result=await c.process_conda_package(PAGE,'1.0')
    assert result['copyright_notice']==NOTICE
    assert reader.await_count==8 and 1<peak<=3


@pytest.mark.asyncio
@pytest.mark.parametrize('entry',['cli','api'])
@pytest.mark.parametrize('issue',['none','timeout','wrong_version','checksum','missing_notice','unexpected_supplement'])
@pytest.mark.parametrize('pinned',[False,True])
async def test_entrypoints_preserve_api_link_risk_and_never_retry_another_ecosystem(setup,monkeypatch,tmp_path,entry,issue,pinned):
    import api
    import main
    module=main if entry=='cli' else api
    def forbidden(*args,**kwargs):raise AssertionError('Unexpected fallback audit')
    monkeypatch.setattr(module,'process_github_repository',AsyncMock(side_effect=forbidden))
    monkeypatch.setattr(module,'process_direct_archive_url',AsyncMock(side_effect=forbidden))
    monkeypatch.setattr(purl_fallback,'build_fallback_purl',forbidden)
    monkeypatch.setattr(module,'process_conda_package',c.process_conda_package)
    build=distribution();path=archive_file(tmp_path,build,issue=issue)
    url='https://conda.anaconda.org/bioconda/'+build['basename']
    serve(monkeypatch,[build]);downloads(monkeypatch,{url:path},issue=issue)
    if issue=='unexpected_supplement':monkeypatch.setattr(c,'_supplement_copyright',AsyncMock(side_effect=RuntimeError('reader failed')))
    monkeypatch.chdir(tmp_path)
    # An unrelated manager value must not turn a copyright miss into purl retry.
    rows=pd.DataFrame([dict(name='demo',version='1.0',github_url=url if pinned else PAGE,package_manager='npm',serial_number='0001')])
    result=(await (main.process_all_repos(None,rows) if entry=='cli' else api._process_repositories(None,rows)))[0]
    assert_api_result(result)
    assert result['serial_number']=='0001' and result['package_manager']=='npm'
    frame=api._generate_output([result])
    assert frame.iloc[0]['concluded_license']==frame.iloc[0]['concluded_license_semicolon']=='GPL-3.0-only'
    assert frame.iloc[0]['risk_level']=='高风险' and frame.iloc[0]['license_files']==RELEASE
    assert frame.iloc[0]['copyright_notice']==(NOTICE if issue=='none' else
        'Copyright demo Original author and authors' if issue=='unexpected_supplement' else result['copyright_notice'])
    module.process_github_repository.assert_not_awaited()
    module.process_direct_archive_url.assert_not_awaited()


@pytest.mark.parametrize('entry',['cli','api'])
@pytest.mark.parametrize('failure',[False,True])
def test_actual_excel_export_keeps_copyright_api_link_license_and_risk(setup,monkeypatch,tmp_path,entry,failure):
    from fastapi.testclient import TestClient
    import api
    import main
    module=main if entry=='cli' else api
    def forbidden(*args,**kwargs):raise AssertionError('Unexpected fallback audit')
    monkeypatch.setattr(module,'process_github_repository',AsyncMock(side_effect=forbidden))
    monkeypatch.setattr(module,'process_direct_archive_url',AsyncMock(side_effect=forbidden))
    monkeypatch.setattr(purl_fallback,'build_fallback_purl',forbidden)
    build=distribution();path=archive_file(tmp_path,build)
    url='https://conda.anaconda.org/bioconda/'+build['basename']
    serve(monkeypatch,[build]);downloads(monkeypatch,{url:path},issue='timeout' if failure else 'none')
    stream=BytesIO()
    pd.DataFrame([dict(name='demo',version='1.0',github_url=PAGE,package_manager='conda',serial_number='0001')]).to_excel(stream,index=False)
    monkeypatch.chdir(tmp_path)
    if entry=='cli':
        monkeypatch.setattr(main,'initialize_api',AsyncMock(return_value=object()))
        (tmp_path/'input.xlsx').write_bytes(stream.getvalue())
        asyncio.run(main.main_async())
        content=(tmp_path/'outputs/output_latest.xlsx').read_bytes()
    else:
        monkeypatch.setattr(api,'get_github_api',AsyncMock(return_value=object()))
        with TestClient(api.app) as client:
            response=client.post('/api/v1/analyze-and-download',files={
                'file':('input.xlsx',stream.getvalue(),'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')})
        assert response.status_code==200
        content=response.content
    frame=pd.read_excel(BytesIO(content),dtype={'serial_number':str})
    assert len(frame)==1 and frame.iloc[0]['serial_number']=='0001'
    assert frame.iloc[0]['license_files']==RELEASE
    assert frame.iloc[0]['concluded_license']==frame.iloc[0]['concluded_license_semicolon']=='GPL-3.0-only'
    assert frame.iloc[0]['risk_level']=='高风险'
    if failure:assert frame.iloc[0]['copyright_notice'].endswith('demo original author and authors')
    else:assert frame.iloc[0]['copyright_notice']==NOTICE
    assert not any(column.startswith('_') for column in frame.columns)
