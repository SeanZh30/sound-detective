"""Record six real browser scenes with disclosed synthetic narration (macOS)."""
import json
import os
import re
import subprocess
import time
from pathlib import Path
import soundfile as sf
import imageio_ffmpeg
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/hw4/video';OUT.mkdir(parents=True,exist_ok=True)
FF=imageio_ffmpeg.get_ffmpeg_exe()
script=(ROOT/'training/hw4/demo-script.txt').read_text()
texts=re.split(r'\n\d\. [A-Z ]+\n',script)[1:]
assert len(texts)==6
raw=[]
for i,text in enumerate(texts):
    f=OUT/f'narration-{i}.txt';f.write_text(text.strip())
    a=OUT/f'narration-{i}.aiff'
    subprocess.run(['say','-v','Samantha','-r','155','-f',str(f),'-o',str(a)],check=True)
    raw.append(sf.info(a).duration)
scale=261/sum(raw) # six scenes with 1.5 seconds of padding total 270 seconds
lengths=[]
for i,d in enumerate(raw):
    wav=OUT/f'narration-{i}.wav'
    subprocess.run([FF,'-y','-i',str(OUT/f'narration-{i}.aiff'),'-af',f'atempo={1/scale}','-ar','44100',str(wav)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    lengths.append(sf.info(wav).duration+1.5)
examples=json.loads((ROOT/'training/hw4/results/examples.json').read_text())
success=next(x for x in examples if x['case']=='success' and x['actual']==3)
failures=[x for x in examples if x['case']=='failure']
failure=next((x for x in failures if x['actual']==7),failures[0])
with sync_playwright() as p:
    browser=p.chromium.launch()
    for i,seconds in enumerate(lengths):
        context=browser.new_context(viewport={'width':1440,'height':900},record_video_dir=str(OUT),record_video_size={'width':1440,'height':900})
        page=context.new_page();video=page.video
        page.goto(os.environ.get('SOUND_APP_URL', 'http://127.0.0.1:5173/#hw4'));page.wait_for_function("document.querySelector('select').options.length > 1")
        # Allow the page to load before scheduling scene actions.
        initial=time.monotonic();actions=[]
        if i==1:
            actions=[(3,lambda:page.get_by_label('Or explore a test recording').select_option(success['filename'])),
                     (8,lambda:page.locator('audio').evaluate('(a)=>a.play()')),
                     (13,lambda:page.get_by_role('button',name='Compare models →').click()),
                     (18,lambda:page.locator('.h4-section-title').scroll_into_view_if_needed())]
        elif i==2:
            actions=[(3,lambda:page.get_by_label('Upload WAV',exact=True).set_input_files(str(ROOT/'data/raw/urbansound8k/UrbanSound8K/audio/fold1'/success['filename']))),
                     (7,lambda:page.get_by_role('button',name='Compare models →').click()),
                     (12,lambda:page.locator('.h4-section-title').scroll_into_view_if_needed()),
                     (22,lambda:page.get_by_role('button',name='Export results ↓').click())]
        elif i==3:
            page.get_by_role('tab',name='02 / Experiment evidence').click()
            page.locator('.h4-evidence-grid').scroll_into_view_if_needed()
        elif i==4:
            page.get_by_role('tab',name='02 / Experiment evidence').click()
            page.locator('.h4-stat-grid').scroll_into_view_if_needed()
            def failure_demo():
                page.get_by_role('tab',name='01 / Prediction studio').click()
                page.get_by_label('Or explore a test recording').select_option(failure['filename'])
                page.get_by_role('button',name='Compare models →').click()
                page.get_by_role('heading',name='One recording. Three perspectives.').wait_for()
                page.locator('.h4-section-title').scroll_into_view_if_needed()
            actions=[(seconds*.65,failure_demo)]
        elif i==5:
            page.get_by_role('tab',name='02 / Experiment evidence').click()
            page.locator('.h4-evidence-grid').scroll_into_view_if_needed()
            actions=[(seconds*.60,lambda:page.locator('.h4-note').last.scroll_into_view_if_needed())]
        for when,action in actions:
            delay=when-(time.monotonic()-initial)
            if delay>0:page.wait_for_timeout(delay*1000)
            action()
        remain=seconds-(time.monotonic()-initial)
        if remain>0:page.wait_for_timeout(remain*1000)
        await_path=video.path()
        context.close()
        target=OUT/f'scene-{i}.mp4'
        subprocess.run([FF,'-y','-i',str(await_path),'-i',str(OUT/f'narration-{i}.wav'),'-t',str(seconds),'-vf','fps=24,format=yuv420p','-af','apad','-c:v','libx264','-preset','fast','-crf','23','-c:a','aac','-movflags','+faststart',str(target)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        print(f'Completed scene {i+1}/6 ({seconds:.1f}s)',flush=True)
    browser.close()
concat=OUT/'concat.txt';concat.write_text(''.join(f"file 'scene-{i}.mp4'\n" for i in range(6)))
subprocess.run([FF,'-y','-f','concat','-safe','0','-i',str(concat),'-c','copy','-movflags','+faststart',str(OUT.parent/'sound-detective-hw4-demo.mp4')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
(OUT.parent/'video-metadata.json').write_text(json.dumps({'duration_seconds':sum(lengths),'scenes':6,'narration':'macOS Samantha synthetic voice','visuals':'actual application recorded with Playwright'},indent=2))
print('Demo complete',flush=True)
