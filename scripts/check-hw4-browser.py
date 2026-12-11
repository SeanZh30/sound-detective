"""Live end-to-end check against running Vite and FastAPI servers."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/hw4';OUT.mkdir(parents=True,exist_ok=True)
examples=json.loads((ROOT/'training/hw4/results/examples.json').read_text())
success=next(x for x in examples if x['case']=='success' and x['actual']==3)
failures=[x for x in examples if x['case']=='failure']
failure=next((x for x in failures if x['actual']==7),failures[0])
with sync_playwright() as p:
    browser=p.chromium.launch()
    page=browser.new_page(viewport={'width':1440,'height':1000},device_scale_factor=1)
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(os.environ.get('SOUND_APP_URL', 'http://127.0.0.1:5173/#hw4'))
    page.get_by_role('option',name='Choose a held-out example').wait_for(state='attached')
    page.wait_for_function("document.querySelector('select').options.length > 1")
    page.screenshot(path=str(OUT/'studio.png'),full_page=True)
    page.get_by_label('Or explore a test recording').select_option(success['filename'])
    page.get_by_role('button',name='Compare models →').click()
    page.get_by_role('heading',name='One recording. Three perspectives.').wait_for()
    assert page.get_by_text('Matches ground truth',exact=True).count()>=1
    page.screenshot(path=str(OUT/'prediction.png'),full_page=True)
    with page.expect_download() as download:
        page.get_by_role('button',name='Export results ↓').click()
    download.value.save_as(str(OUT/'prediction-export.json'))
    payload=json.loads((OUT/'prediction-export.json').read_text())
    assert len(payload['predictions'])==3
    page.get_by_label('Or explore a test recording').select_option(failure['filename'])
    page.get_by_role('button',name='Compare models →').click()
    page.get_by_role('heading',name='One recording. Three perspectives.').wait_for()
    assert page.get_by_text('Does not match ground truth',exact=True).count()>=1
    page.screenshot(path=str(OUT/'failure.png'),full_page=True)
    upload=ROOT/'data/raw/urbansound8k/UrbanSound8K/audio/fold1'/success['filename']
    page.get_by_label('Upload WAV',exact=True).set_input_files(str(upload))
    page.get_by_role('button',name='Compare models →').click()
    page.get_by_role('heading',name='One recording. Three perspectives.').wait_for()
    assert 'User upload' in page.locator('.h4-caption').inner_text()
    page.get_by_role('tab',name='02 / Experiment evidence').click()
    page.get_by_role('heading',name='Evidence behind the predictions.').wait_for()
    page.screenshot(path=str(OUT/'evidence.png'),full_page=True)
    page.set_viewport_size({'width':390,'height':844})
    page.screenshot(path=str(OUT/'mobile-evidence.png'),full_page=True)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    page.get_by_role('tab',name='01 / Prediction studio').click()
    page.screenshot(path=str(OUT/'mobile-prediction.png'),full_page=True)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    assert not errors,errors
    (OUT/'browser-verification.json').write_text(json.dumps({'checks':['sample success','sample failure','real WAV upload','JSON export','metrics','mobile no horizontal overflow','no JavaScript errors'],'passed':True},indent=2))
    browser.close()
print('All live browser checks passed.')
