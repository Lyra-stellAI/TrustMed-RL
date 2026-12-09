"""Run the prepared order-set experiment on one ephemeral Vast instance."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import dotenv_values

CODE=Path(__file__).resolve().parent
ROOT=CODE.parents[2]
DATA=ROOT/"analysis/order_sets_20261203"
LABEL="trustmed-ordersets-20261203"
RECEIPT=DATA/"rental.json"
API="https://console.vast.ai/api/v0/"
ARMS=("bert","smollm","qwen","openjev")
IMAGE="pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime"


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(d):
    p=RECEIPT.with_suffix(".tmp")
    p.write_text(json.dumps(d,indent=2)+"\n",encoding="utf-8")
    p.replace(RECEIPT)


def api_client():
    session=requests.Session()
    vals={k.lower():v for k,v in dotenv_values(ROOT/".env").items()}
    session.headers["Authorization"]="Bearer "+vals["vastai_api_key"]
    return session


def api(s,method,route,**kwargs):
    r=s.request(method,API+route,timeout=30,**kwargs)
    r.raise_for_status()
    return r.json()


def offers(s):
    filters={"verified":{"eq":True},"external":{"eq":False},"rentable":{"eq":True},"rented":{"eq":False},
             "num_gpus":{"eq":1},"gpu_ram":{"gte":39000},"cpu_ram":{"gte":45000},"disk_space":{"gte":75},
             "inet_down":{"gte":500},"reliability2":{"gte":0.97},"cuda_max_good":{"gte":12.8},
             "direct_port_count":{"gte":1},"dph_total":{"lte":1.80},"allocated_storage":75,
             "type":"on-demand","order":[["dph_total","asc"]],"limit":200}
    rows=api(s,"POST","bundles/",json=filters)["offers"]
    allowed=[r for r in rows if any(m in r["gpu_name"] for m in ("A100","H100","H200","RTX PRO 6000","L40S","A6000"))
             and r.get("inet_up_cost",1)<=.01 and r.get("inet_down_cost",1)<=.005]
    def projected(r):
        hours=.36 if ("H100" in r["gpu_name"] or "H200" in r["gpu_name"]) else .57 if "A100" in r["gpu_name"] else .78
        return (hours+22*8000/r["inet_down"]/3600)*r["dph_total"]+22*r["inet_down_cost"]
    return sorted(allowed,key=projected)


def state(s,i):
    r=s.get(API+f"instances/{i}/",params={"owner":"me"},timeout=15)
    if r.status_code in (404,410):
        return None
    r.raise_for_status()
    data=r.json()["instances"]
    return next((x for x in data if x["id"]==i),None) if isinstance(data,list) else data


def release(s,r):
    for n in range(10):
        try:
            d=state(s,r["instance_id"])
            if not d or d.get("actual_status") in ("destroyed","terminated"):
                r.update(release_confirmed=True,released_utc=utc())
                start=datetime.fromisoformat(r["requested_utc"])
                r["estimated_compute_and_disk_usd"]=round((datetime.now(timezone.utc)-start).total_seconds()*r["hourly_usd"]/3600,4)
                save(r)
                print("Destruction verified",flush=True)
                return
            if d.get("label")!=LABEL:
                raise RuntimeError("Instance label mismatch")
            if n in (0,3,6):
                api(s,"DELETE",f"instances/{r['instance_id']}/",json={})
        except requests.RequestException:
            if n==9:
                raise
        time.sleep(3)
    raise RuntimeError("Provider has not confirmed destruction")


def bundle(target):
    with tarfile.open(target,"w:gz",compresslevel=3) as a:
        for f in ("experiment.py","objective.py","worker.sh","tool_selector.py","tool_catalog.py","reasoning_text.py","legacy_order_arguments.json"):
            a.add(CODE/f,arcname=f)
        manifest=DATA/"experiment_splits.json"
        if manifest.exists():
            files=["actions.json",manifest.name,*json.loads(manifest.read_bytes())["files"].values()]
            if (DATA/"tool_catalog.json").exists():
                files.append("tool_catalog.json")
            else:
                for arm in ARMS:
                    a.add(ROOT/"analysis/order_sets_20261203/models"/(arm+".pt"),arcname="baseline/"+arm+".pt")
        else:
            files=["actions.json","train.jsonl","calibration.jsonl","validation.jsonl","test.jsonl","blind_cases.json","intent_review.tsv"]
        for f in files:
            a.add(DATA/f,arcname="data/"+f)


def system(args,timeout=40,required=True):
    run=subprocess.run(args,capture_output=True,encoding="utf-8",errors="replace",timeout=timeout)
    if required and run.returncode:
        raise RuntimeError((run.stderr+" "+run.stdout)[-1500:])
    return run


def download(arm,ssh,scp,r):
    local=DATA/"models"
    local.mkdir(exist_ok=True)
    tails=(".pt","_metrics.json","_scores.npz") if (DATA/"experiment_splits.json").exists() else (".pt","_test.jsonl","_intent_review.jsonl","_metrics.json")
    for tail in tails:
        name=arm+tail
        remote="/workspace/order_sets/models/"+name
        checksum=ssh("sha256sum "+remote).stdout.split()[0]
        dst=local/(name+".part")
        scp(remote,dst,True)
        if hashlib.sha256(dst.read_bytes()).hexdigest()!=checksum:
            raise RuntimeError("Result transfer checksum mismatch")
        dst.replace(local/name)
    r["downloaded"].append(arm)
    save(r)


def inspect_worker(session):
    r=json.loads(RECEIPT.read_bytes())
    d=state(session,r["instance_id"])
    if not d or d.get("label")!=LABEL:
        raise RuntimeError("No matching active experiment")
    dirs=[p for p in Path(tempfile.gettempdir()).glob("trustmed-order-sets-*") if (p/"job_key.pub").exists() and (p/"known_hosts").exists()]
    ports=d.get("ports") or {}
    routes=[]
    if d.get("public_ipaddr") and ports.get("22/tcp"):
        routes.append((d["public_ipaddr"],ports["22/tcp"][0]["HostPort"]))
    if d.get("ssh_host") and d.get("ssh_port"):
        routes.append((d["ssh_host"],d["ssh_port"]))
    for td in dirs:
        for host,port in routes:
            args=["ssh","-i",str(td/"job_key"),"-o","IdentitiesOnly=yes","-o","BatchMode=yes","-o","ConnectTimeout=5",
                  "-o","StrictHostKeyChecking=yes","-o","UserKnownHostsFile="+str(td/"known_hosts"),"-p",str(port),"root@"+host]
            probe="cd /workspace/order_sets || exit 2; date -u; cat statuses 2>/dev/null; df -h . | tail -1; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; du -sh hf/hub/models--openjev* 2>/dev/null; tail -c 600 openjev.log; true"
            result=system([*args,probe],required=False)
            if result.returncode==0:
                print(result.stdout)
                return
    raise RuntimeError("Live job transport is not available")


def run(s,arms):
    if RECEIPT.exists():
        previous=json.loads(RECEIPT.read_bytes())
        if not previous.get("release_confirmed"):
            raise RuntimeError("This job still owns an instance; use the saved receipt")
        RECEIPT.rename(DATA/f"rental_{previous['instance_id']}.json")
    avoided={json.loads(p.read_bytes())["machine_id"] for p in DATA.glob("rental_*.json")}
    choices=[x for x in offers(s) if x["machine_id"] not in avoided]
    with tempfile.TemporaryDirectory(prefix="trustmed-order-sets-") as td:
        tmp=Path(td)
        key=tmp/"job_key"
        system(["ssh-keygen","-q","-t","ed25519","-N","","-f",str(key)])
        bundle(tmp/"dataset.tar.gz")
        for offer in choices[:5]:
            result=api(s,"PUT",f"asks/{offer['id']}/",json={"client_id":"me","image":IMAGE,"disk":75,
                  "runtype":"ssh_direc ssh_proxy","label":LABEL,"cancel_unavail":True})
            if result.get("success") and result.get("new_contract"):
                break
        else:
            raise RuntimeError("No eligible GPU available")
        i=int(result["new_contract"])
        started=time.monotonic()
        r={"instance_id":i,"label":LABEL,"machine_id":offer["machine_id"],"gpu":offer["gpu_name"],
           "hourly_usd":offer["dph_total"],"requested_utc":utc(),"release_confirmed":False,"downloaded":[]}
        try:
            save(r)
            print("Rented",r["gpu"],i,"at",r["hourly_usd"],"USD/hour",flush=True)
            api(s,"POST",f"instances/{i}/ssh/",json={"ssh_key":key.with_suffix(".pub").read_text().strip()})
            opts=["-i",str(key),"-o","IdentitiesOnly=yes","-o","BatchMode=yes","-o","ConnectTimeout=6",
                  "-o","StrictHostKeyChecking=accept-new","-o","UserKnownHostsFile="+str(tmp/"known_hosts")]
            last=""
            while time.monotonic()-started<650:
                d=state(s,i) or {}
                msg=str(d.get("actual_status","creating"))+" "+str(d.get("status_msg",""))[:100]
                if msg!=last:
                    print(msg,flush=True)
                    last=msg
                routes=[]
                ports=d.get("ports") or {}
                if d.get("public_ipaddr") and ports.get("22/tcp"):
                    routes.append((d["public_ipaddr"],ports["22/tcp"][0]["HostPort"]))
                if d.get("ssh_host") and d.get("ssh_port"):
                    routes.append((d["ssh_host"],d["ssh_port"]))
                ready=False
                for host,port in routes:
                    addr="root@"+host
                    def ssh(cmd,timeout=40,required=True):
                        return system(["ssh",*opts,"-p",str(port),addr,cmd],timeout,required)
                    def scp(remote,local,fetch):
                        paths=[addr+":"+remote,str(local)] if fetch else [str(local),addr+":"+remote]
                        return system(["scp","-O",*opts,"-P",str(port),*paths],timeout=600)
                    if ssh("echo READY",timeout=15,required=False).stdout.strip()=="READY":
                        ready=True
                        break
                if ready:
                    break
                time.sleep(12)
            else:
                raise TimeoutError("Provider SSH did not become ready")
            ssh("mkdir -p /workspace/order_sets")
            scp("/workspace/order_sets/dataset.tar.gz",tmp/"dataset.tar.gz",False)
            ssh("cd /workspace/order_sets && tar -xzf dataset.tar.gz")
            launch=("import subprocess; d='/workspace/order_sets'; "
                    "log=open(d+'/run.log','wb'); "
                    "subprocess.Popen(['bash','-c','bash worker.sh "+" ".join(arms)+"; echo finished > done'],"
                    "cwd=d,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)")
            ssh('python -c "'+launch+'"')
            last=""
            failures=0
            limit=14400 if (DATA/"experiment_splits.json").exists() else 7000
            while time.monotonic()-started<limit:
                try:
                    q=ssh("cd /workspace/order_sets; cat statuses 2>/dev/null; test -f done && echo DONE; tail -1 run.log; for f in bert smollm qwen openjev; do test -f \"$f.log\" && tail -c 260 \"$f.log\" | tail -1; done; true",required=False)
                except (OSError,subprocess.TimeoutExpired):
                    q=None
                if q is None or q.returncode:
                    failures+=1
                    if failures>15:
                        raise RuntimeError("Lost connection to rental")
                else:
                    failures=0
                    progress=q.stdout.strip()
                    if progress!=last:
                        print(progress[-1100:],flush=True)
                        last=progress
                    for a in arms:
                        if a+" 0" in progress.splitlines() and a not in r["downloaded"]:
                            download(a,ssh,scp,r)
                    if "DONE" in progress.splitlines():
                        for name in ["run","install",*arms]:
                            remote="/workspace/order_sets/"+name+".log"
                            if ssh("test -f "+remote,required=False).returncode==0:
                                scp(remote,DATA/(name+"_worker.log"),True)
                        if set(r["downloaded"])!=set(arms):
                            raise RuntimeError("Some arms failed; worker logs have been saved")
                        break
                time.sleep(12)
            else:
                raise TimeoutError("Rental time limit reached")
        finally:
            release(s,r)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("quote","run","cleanup","status","inspect"))
    cli.add_argument("arms",nargs="*")
    cli.add_argument("--sft-rl",action="store_true",help="Use the SFT + RL dataset and its own rental receipt")
    cli.add_argument("--reasoning-tools",action="store_true",help="Use the reasoning-only tool-selection dataset and its receipt")
    a=cli.parse_args()
    if a.sft_rl:
        DATA=ROOT/"analysis/order_sets_sft_rl_20261203"
        LABEL="trustmed-order-sft-rl-20261203"
        RECEIPT=DATA/"rental.json"
    if a.reasoning_tools:
        DATA=ROOT/"analysis/order_tools_reasoning_20261203"
        LABEL="trustmed-reasoning-tools-20261203"
        RECEIPT=DATA/"rental.json"
    if set(a.arms)-set(ARMS):
        raise ValueError("Unknown model")
    session=api_client()
    if a.command=="quote":
        print([{k:o[k] for k in ("gpu_name","dph_total","inet_down")} for o in offers(session)[:3]])
    elif a.command=="cleanup":
        release(session,json.loads(RECEIPT.read_bytes()))
    elif a.command=="status":
        r=json.loads(RECEIPT.read_bytes())
        item=state(session,r["instance_id"]) or {}
        print({k:item.get(k) for k in ("label","actual_status","cur_state","status_msg","gpu_util","gpu_mem_usage")})
    elif a.command=="inspect":
        inspect_worker(session)
    else:
        run(session,a.arms or list(ARMS))
