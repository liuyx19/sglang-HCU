#!/usr/bin/env python3
import argparse,json,urllib.request

p=argparse.ArgumentParser();p.add_argument('--url',required=True);a=p.parse_args()
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(a.url.rstrip('/')+'/workers',timeout=30) as response:workers=json.load(response)
print('WORKERS',json.dumps(workers,ensure_ascii=False))
body=json.dumps(dict(text='你好，请用一句话介绍你自己。',sampling_params=dict(temperature=0,max_new_tokens=32),stream=False)).encode()
request=urllib.request.Request(a.url.rstrip('/')+'/generate',data=body,headers={'Content-Type':'application/json'})
with opener.open(request,timeout=1200) as response:result=json.load(response)
assert result.get('output_ids') or result.get('text'),result
print('GENERATION',json.dumps(result,ensure_ascii=False))
