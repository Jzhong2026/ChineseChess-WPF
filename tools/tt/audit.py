"""Replay completed TT self-play through the frozen baseline rules, not its AI.
Verify pairing, every action, terminal reasons and real search counters.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import statistics
from compare import Worker, digest


def require(value, message):
    if not value: raise RuntimeError(message)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--referee',type=Path)
    args=parser.parse_args()
    run=args.run
    meta=json.loads((run/'metadata.json').read_text())
    summary=json.loads((run/'summary.json').read_text())
    games=json.loads((run/'games.json').read_text())
    moves=[json.loads(line) for line in (run/'moves.jsonl').read_text().splitlines()]
    require(len(games)==meta['games']==summary['Games'],'Incomplete game scope')
    require([g['Game'] for g in games]==list(range(1,len(games)+1)),'Missing/repeated game IDs')
    require(digest(meta['model_path'])==meta['model_sha256'],'Model changed')
    require(digest(meta['opening_path'])==meta['opening_sha256'],'Opening book changed')
    for field in ['NeuralSha256','WorkerSha256','ModelSha256','Mode','Runtime']:
        require(meta['baseline'][field]==meta['candidate'][field],'Different evaluator/harness: '+field)
    require(meta['baseline']['CoreSha256']!=meta['candidate']['CoreSha256'],'Same Core, no TT comparison')
    openings={r['GameId']:r for r in map(json.loads,Path(meta['opening_path']).read_text(encoding='utf-8-sig').splitlines()) if r['MoveIndex']==8}
    trace=defaultdict(list)
    for row in moves: trace[row['Game']].append(row)
    require(set(trace)==set(range(1,len(games)+1)),'Trace scope mismatch')
    referee=args.referee or Path(meta['baseline_path'])
    worker=Worker(referee,meta['engine'],Path(meta['model_path']),run/'audit-referee.stderr.log')
    try:
        require(worker.hello['CoreSha256']==meta['baseline']['CoreSha256'],'Referee is not the frozen baseline')
        for game in games:
            history=list(openings[game['Opening']]['History'])
            expected_side='Red' if game['Game']%2 else 'Black'
            require(game['CandidateSide']==expected_side,'Wrong color assignment')
            counts=Counter()
            for count in range(len(history)+1):
                state=worker.request('position',history[:count]);counts[state['Key']]+=1
            rows=trace[game['Game']]
            require(len(rows)==game['Plies'],'Wrong trace length')
            ended=False
            for ply,row in enumerate(rows,1):
                require(not ended,'Move after game end')
                require(row['Ply']==ply and row['Opening']==game['Opening'],'Wrong ply/opening')
                require(row['Side']==state['Side'],'Wrong mover')
                require(row['Actor']==('candidate' if state['Side']==expected_side else 'baseline'),'Wrong actor')
                require(row['Action'] in state['Legal'],'Illegal action')
                require(row['TimeMs']>=0 and row['Stats']['Nodes']>=0,'Invalid search measurements')
                history.append(row['Action']);state=worker.request('position',history);counts[state['Key']]+=1
                ended=state['Status'] in ['RedWins','BlackWins'] or counts[state['Key']]>=3
            if state['Status'] in ['RedWins','BlackWins']:
                winner='Red' if state['Status']=='RedWins' else 'Black'
                outcome='Win' if winner==expected_side else 'Loss'
                reason='Checkmate' if state['InCheck'] else 'NoLegalMoves'
            else:
                require(counts[state['Key']]>=3 or len(rows)==meta['max_plies'],'Unjustified draw')
                outcome='Draw';reason='ThreefoldRepetition' if counts[state['Key']]>=3 else 'PlyLimit'
            require((game['Outcome'],game['Reason'])==(outcome,reason),'Recorded outcome disagrees with replay')
            if meta['engine']=='nnue':
                for actor in ['baseline','candidate']:
                    require(sum(r['NeuralEvaluations'] for r in rows if r['Actor']==actor)>0,'No real ONNX evaluation')
    finally: worker.close()
    pairs=defaultdict(list)
    for g in games:pairs[g['Opening']].append(g)
    require(len(pairs)==len(games)//2,'Unpaired opening count')
    require(all(len(p)==2 and {g['CandidateSide'] for g in p}=={'Red','Black'} for p in pairs.values()),'Color pairing failed')
    counts=Counter(g['Outcome'] for g in games)
    score=(counts['Win']+.5*counts['Draw'])/len(games)
    require((counts['Win'],counts['Loss'],counts['Draw'],score)==(summary['Wins'],summary['Losses'],summary['Draws'],summary['ScoreRate']),'Summary disagrees')
    def stats(actor):
        r=[m for m in moves if m['Actor']==actor]
        return dict(moves=len(r),mean_ms=statistics.fmean(m['TimeMs'] for m in r),max_ms=max(m['TimeMs'] for m in r),
                    mean_depth=statistics.fmean(m['Stats']['DepthReached'] for m in r),
                    mean_nodes=statistics.fmean(m['Stats']['Nodes'] for m in r),
                    total_tt_score_hits=sum(m['Stats']['TtScoreHits'] for m in r),
                    actual_onnx_calls=sum(m['NeuralEvaluations'] for m in r),
                    managed_allocated_bytes=sum(m['AllocatedBytes'] for m in r))
    pair_scores=[sum(1 if g['Outcome']=='Win' else .5 if g['Outcome']=='Draw' else 0 for g in pair)/2 for pair in pairs.values()]
    rng=random.Random(20261124)
    bootstrap=sorted(statistics.fmean(rng.choices(pair_scores,k=len(pair_scores))) for _ in range(20000))
    result=dict(ReplayPassed=True,Games=len(games),Openings=len(pairs),Wins=counts['Win'],Losses=counts['Loss'],Draws=counts['Draw'],ScoreRate=score,
                Baseline=stats('baseline'),Candidate=stats('candidate'),TraceSha256=digest(run/'moves.jsonl'),
                PairedOpeningBootstrap95=[bootstrap[499],bootstrap[19499]],
                Interpretation='Conditional paired-opening sample estimate, not human Elo or a universal strength guarantee.')
    (run/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
