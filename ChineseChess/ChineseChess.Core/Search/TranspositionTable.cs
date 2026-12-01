using ChineseChess.Models;

namespace ChineseChess.Search;

/// <summary>Bounded four-way TT. Score reuse verifies board AND checked-history
/// signatures. Another history can supply only a legal-move ordering hint.</summary>
public sealed class TranspositionTable
{
    public const byte Exact = 0, Lower = 1, Upper = 2;
    private const int Ways = 4;
    private const double MateThreshold = AlphaBetaSearch.MateScore - 10_000;
    private readonly Cell[] _cells;
    private readonly int _buckets;
    private uint _generation = 1;
    private uint _age;
    public int Count { get; private set; }
    private struct Cell
    {
        public ulong Hash, Context;
        public uint Generation;
        public uint Age;
        public Entry? Entry;
    }
    public TranspositionTable(int capacity = 250_000)
    {
        if (capacity < 1) throw new ArgumentOutOfRangeException(nameof(capacity));
        _cells = new Cell[capacity];
        _buckets = (capacity - 1) / Ways + 1;
    }
    public sealed record Entry(int Depth, double Score, byte Flag, Move? BestMove);
    /// <summary>Invalidate in O(1); old generations never probe as current.</summary>
    public void Clear()
    {
        if (++_generation == 0) { Array.Clear(_cells); _generation = 1; }
        Count = 0;
        _age = 0;
    }
    /// <summary>Keep valid scores across moves; age only affects replacement.
    /// Context and AI-side signatures, plus mate normalization, protect reuse.</summary>
    public void NewSearch()
    {
        if (++_age == 0) { Clear(); _age = 1; }
    }
    private static double ToStoredScore(double score, int ply) => score >= MateThreshold ? score + ply
        : score <= -MateThreshold ? score - ply : score;
    private static double FromStoredScore(double score, int ply) => score >= MateThreshold ? score - ply
        : score <= -MateThreshold ? score + ply : score;
    private static Entry Restore(Entry entry, int ply)
    {
        var score = FromStoredScore(entry.Score, ply);
        return score == entry.Score ? entry : entry with { Score = score };
    }
    public bool TryProbe(ulong hash, int depth, double alpha, double beta, out Entry? entry,
        out bool cutoff, int depthFromRoot = 0, ulong historyContext = 0)
    {
        var start = (int)(hash % (ulong)_buckets) * Ways;
        var end = Math.Min(start + Ways, _cells.Length);
        Entry? hint = null;
        cutoff = false;
        for (var i = start; i < end; i++)
        {
            ref var cell = ref _cells[i];
            if (cell.Generation != _generation || cell.Hash != hash) continue;
            var found = cell.Entry!;
            if (cell.Context != historyContext)
            {
                if (hint is null || found.Depth > hint.Depth) hint = found;
                continue;
            }
            entry = Restore(found, depthFromRoot);
            cell.Age = _age;
            if (entry.Depth >= depth)
                cutoff = entry.Flag switch
                {
                    Exact => true, Lower => entry.Score >= beta,
                    Upper => entry.Score <= alpha, _ => false,
                };
            return true;
        }
        entry = hint is null ? null : Restore(hint, depthFromRoot);
        return entry is not null;
    }
    public void Store(ulong hash, Entry entry, int depthFromRoot = 0, ulong historyContext = 0)
    {
        var score = ToStoredScore(entry.Score, depthFromRoot);
        if (score != entry.Score) entry = entry with { Score = score };
        var start = (int)(hash % (ulong)_buckets) * Ways;
        var end = Math.Min(start + Ways, _cells.Length);
        var empty = -1;
        var victim = start;
        for (var i = start; i < end; i++)
        {
            ref var cell = ref _cells[i];
            if (cell.Generation != _generation)
            {
                if (empty < 0) empty = i;
                continue;
            }
            if (cell.Hash == hash && cell.Context == historyContext)
            {
                var current = cell.Entry!;
                if (!ShouldReplace(current, entry))
                {
                    if (current.BestMove is null && entry.BestMove is not null)
                        cell.Entry = current with { BestMove = entry.BestMove };
                    return;
                }
                if (entry.BestMove is null && current.BestMove is not null)
                    entry = entry with { BestMove = current.BestMove };
                cell.Entry = entry;
                cell.Age = _age;
                return;
            }
            if (_cells[victim].Generation != _generation || Quality(cell) < Quality(_cells[victim])) victim = i;
        }
        var target = empty >= 0 ? empty : victim;
        if (empty < 0 && _cells[target].Age == _age && entry.Depth < _cells[target].Entry!.Depth) return;
        if (empty >= 0) Count++;
        _cells[target] = new Cell { Hash = hash, Context = historyContext, Generation = _generation, Age = _age, Entry = entry };
    }
    private int Quality(Cell cell) => cell.Entry!.Depth * 4 + (cell.Entry.Flag == Exact ? 2 : 0)
        - (int)Math.Min(_age - cell.Age, 8U) * 2;
    private static bool ShouldReplace(Entry current, Entry incoming)
    {
        if (incoming.Depth != current.Depth) return incoming.Depth > current.Depth;
        if (current.Flag == Exact && incoming.Flag != Exact) return false;
        if (incoming.Flag == Exact) return true;
        if (current.Flag == incoming.Flag)
            return incoming.Flag == Lower ? incoming.Score >= current.Score : incoming.Score <= current.Score;
        return true;
    }
}
