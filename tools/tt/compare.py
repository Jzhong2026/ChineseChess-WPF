"""Paired TT self-play with isolated old/new Core workers and a frozen referee.

Both workers run the SAME protocol DLL and (for nnue) the SAME neural DLL/model.
Only Core changes. No engine code is downloaded or called. Output must be new.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


class Worker:
    def __init__(self, directory, mode, model, error_log):
        env = dict(os.environ, DOTNET_TieredCompilation='0')
        self.errors = open(error_log, 'w', encoding='utf-8')
        self.proc = subprocess.Popen(['dotnet', str(Path(directory)/'AiMatchRunner.dll'), '--tt-worker', mode, str(model)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
                                     text=True, encoding='utf-8', env=env,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        self.queue = queue.Queue()
        def read():
            for line in self.proc.stdout:
                self.queue.put(line)
            self.queue.put(None)
        threading.Thread(target=read, daemon=True).start()
        self.hello = self.receive()
        if not self.hello.get('Ready'): raise RuntimeError('Worker did not initialize')

    def receive(self, timeout=60):
        line = self.queue.get(timeout=timeout)
        if line is None: raise RuntimeError('Worker exited; inspect stderr evidence')
        return json.loads(line)

    def request(self, command, history=None, budget=1200, depth=3):
        self.proc.stdin.write(json.dumps(dict(Command=command, History=history, BudgetMs=budget, Depth=depth))+'\n')
        self.proc.stdin.flush()
        return self.receive(max(60, budget/1000+30))

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write('{"Command":"quit"}\n'); self.proc.stdin.flush()
                self.proc.wait(timeout=10)
        finally:
            if self.proc.poll() is None: self.proc.kill(); self.proc.wait()
            self.errors.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--openings', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--engine', choices=['nnue','classic'], default='nnue')
    parser.add_argument('--games', type=int, default=40)
    parser.add_argument('--budget-ms', type=int, default=1200)
    parser.add_argument('--max-plies', type=int, default=300)
    parser.add_argument('--benchmark-depth', type=int, default=0, help='Fixed-depth position comparison instead of games')
    args = parser.parse_args()
    if args.games<2 or args.games%2 or args.budget_ms<30: raise ValueError('Need positive even paired games and >=30ms')
    args.output.mkdir(parents=True, exist_ok=False)
    openings=[json.loads(line) for line in args.openings.read_text(encoding='utf-8-sig').splitlines()]
    openings=[r for r in openings if r['MoveIndex']==8][:args.games//2]
    if len(openings)!=args.games//2: raise ValueError('Insufficient paired openings')
    if len({tuple(r['History']) for r in openings})!=len(openings): raise ValueError('Repeated opening history')
    workers=[]
    try:
        for name in ['baseline','candidate']:
            workers.append(Worker(getattr(args,name),args.engine,args.model,args.output/(name+'.stderr.log')))
        base,new=workers
        for worker,directory in zip(workers,[args.baseline,args.candidate]):
            if worker.hello['CoreSha256']!=digest(directory/'ChineseChess.Core.dll'): raise RuntimeError('Loaded wrong Core')
        for field in ['WorkerSha256','NeuralSha256','ModelSha256','Mode','Runtime']:
            if base.hello[field]!=new.hello[field]: raise RuntimeError('Unfair comparison field '+field)
        metadata=dict(engine=args.engine,games=args.games,budget_ms=args.budget_ms,max_plies=args.max_plies,
                      baseline=base.hello,candidate=new.hello,opening_sha256=digest(args.openings),
                      model_sha256=digest(args.model),model_path=str(args.model.resolve()),
                      opening_path=str(args.openings.resolve()),tiered_compilation=False,
                      baseline_path=str(args.baseline.resolve()),candidate_path=str(args.candidate.resolve()),
                      benchmark_depth=args.benchmark_depth,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                      note='Same model/evaluator; old/new Core in separate processes. Baseline rules adjudicate both.')
        (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        if args.benchmark_depth:
            probes=[]
            for i,opening in enumerate(openings):
                result={}
                for index in ([0,1] if i%2==0 else [1,0]):
                    result[['baseline','candidate'][index]]=workers[index].request('benchmark',opening['History'],args.budget_ms,args.benchmark_depth)
                row=dict(opening=opening['GameId'],**result)
                probes.append(row)
                (args.output/'benchmarks.json').write_text(json.dumps(probes,indent=2),encoding='utf-8')
                print(json.dumps(row),flush=True)
            return
        games=[]
        with (args.output/'moves.jsonl').open('x',encoding='utf-8') as trace:
            for game in range(1,args.games+1):
                for w in workers: w.request('reset')
                opening=openings[(game-1)//2]
                history=list(opening['History'])
                # Count initial AND every preloaded opening position.
                counts={}
                for length in range(len(history)+1):
                    state=base.request('position',history[:length])
                    counts[state['Key']]=counts.get(state['Key'],0)+1
                candidate_side='Red' if game%2 else 'Black'
                print(f'START game={game}/{args.games} candidate={candidate_side} opening={opening["GameId"]}',flush=True)
                outcome='Draw'; reason='PlyLimit'; moves=[]
                for ply in range(1,args.max_plies+1):
                    actor='candidate' if state['Side']==candidate_side else 'baseline'
                    worker=new if actor=='candidate' else base
                    response=worker.request('choose',history,args.budget_ms)
                    action=response['Action']
                    if action not in state['Legal']: raise RuntimeError(f'Illegal/null {actor} action in game {game} ply {ply}')
                    row=dict(Game=game,Opening=opening['GameId'],Ply=ply,Side=state['Side'],Actor=actor,**response)
                    moves.append(row);trace.write(json.dumps(row)+'\n');trace.flush();history.append(action)
                    state=base.request('position',history)
                    counts[state['Key']]=counts.get(state['Key'],0)+1
                    if state['Status'] in ['RedWins','BlackWins']:
                        winner='Red' if state['Status']=='RedWins' else 'Black'
                        outcome='Win' if winner==candidate_side else 'Loss'
                        reason='Checkmate' if state['InCheck'] else 'NoLegalMoves';break
                    if counts[state['Key']]>=3: reason='ThreefoldRepetition';break
                    if ply%20==0: print(f'PROGRESS game={game} ply={ply}',flush=True)
                result=dict(Game=game,Opening=opening['GameId'],CandidateSide=candidate_side,Outcome=outcome,Reason=reason,Plies=len(moves))
                games.append(result)
                (args.output/'games.json').write_text(json.dumps(games,indent=2),encoding='utf-8')
                print('RESULT '+json.dumps(result),flush=True)
        wins=sum(g['Outcome']=='Win' for g in games);losses=sum(g['Outcome']=='Loss' for g in games);draws=args.games-wins-losses
        summary=dict(Games=len(games),Wins=wins,Losses=losses,Draws=draws,ScoreRate=(wins+.5*draws)/len(games),
                     MoreWinsThanLosses=wins>losses,Note='Sample result only; distinguish correctness, speed and statistically established strength.')
        if digest(args.model)!=metadata['model_sha256']: raise RuntimeError('Model changed during run')
        if digest(args.openings)!=metadata['opening_sha256']: raise RuntimeError('Opening book changed during run')
        for worker,directory in zip(workers,[args.baseline,args.candidate]):
            for filename,field in [('ChineseChess.Core.dll','CoreSha256'),('ChineseChess.Ai.Neural.dll','NeuralSha256'),('AiMatchRunner.dll','WorkerSha256')]:
                if digest(directory/filename)!=worker.hello[field]: raise RuntimeError('Frozen binary changed: '+str(directory/filename))
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print('COMPLETE '+json.dumps(summary),flush=True)
    except Exception as exc:
        (args.output/'failure.json').write_text(json.dumps(dict(error=repr(exc)),indent=2),encoding='utf-8')
        raise
    finally:
        for worker in workers: worker.close()


if __name__=='__main__': main()
