"""Name-based categories used by the Three.js organ browser."""
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT=Path(__file__).resolve().parents[1]


def test_anatomical_categories_group_spine_and_distinguish_bone_and_soft_tissue(tmp_path):
    node=shutil.which("node")
    if not node:
        pytest.skip("Node.js is not installed")
    source=ROOT/"medview/resources/threejs/viewer.js"
    script=tmp_path/"category-test.mjs"
    script.write_text(r'''
import {readFileSync} from 'node:fs';
const source=readFileSync(process.argv[2],'utf8');
const start=source.indexOf('function organCategory(');
const end=source.indexOf('\nfunction renderOrganList(',start);
if(start<0||end<0)throw new Error('category function missing');
const classify=new Function(`${source.slice(start,end)}; return organCategory;`)();
const result={
  vertebra:classify({name:'vertebrae_L1'}),
  cord:classify({name:'spinal_cord'}),
  bone:classify({name:'femur_left'}),
  soft:classify({name:'lung_upper_lobe_left'}),
  vessel:classify({name:'aorta'}),
};
console.log(JSON.stringify(result));
''',encoding="utf-8")
    result=subprocess.run([node,str(script),str(source)],capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr
    import json
    categories=json.loads(result.stdout)
    assert categories=={"vertebra":"Spine","cord":"Spine","bone":"Bone","soft":"Soft tissue","vessel":"Vessels"}
