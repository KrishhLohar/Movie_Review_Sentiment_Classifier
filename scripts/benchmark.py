"""Small reproducible inference benchmark; not an end-to-end HTTP/browser measure."""
import json,platform,statistics,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sentiment.inference import Predictor
root=Path(__file__).resolve().parents[1]
text='The acting was wonderful and the story was engaging. A beautiful film with excellent performances.'
start=time.perf_counter();predictor=Predictor();load_ms=(time.perf_counter()-start)*1000
predictor.predict(text)
samples=[]
for _ in range(100):
    start=time.perf_counter();predictor.predict(text);samples.append((time.perf_counter()-start)*1000)
result={'scope':'Warm Python inference with feature contributions; excludes HTTP and browser time','iterations':100,'input_characters':len(text),'python':platform.python_version(),'platform':platform.system(),'machine':platform.machine(),'model_load_ms':load_ms,'median_ms':statistics.median(samples),'p95_ms':sorted(samples)[94],'limitations':'Single synthetic sentence and local machine; not general throughput or cold-start guarantee.'}
(root/'verification/benchmark.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
