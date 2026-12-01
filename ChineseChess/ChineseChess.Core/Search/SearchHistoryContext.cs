using ChineseChess.Models;
using ChineseChess.Services;

namespace ChineseChess.Search;

/// <summary>The rule bans revisiting a CHECKED position. Quiet historic boards
/// cannot match such a target. Track the checked-position set, not move order or
/// piece IDs. A capture makes all earlier material counts unreachable.</summary>
internal sealed class SearchHistoryContext
{
    private readonly HashSet<ulong> _checked = new();
    public ulong Fingerprint { get; private set; }
    public bool IsEmpty => _checked.Count == 0;
    public bool Add(ulong hash)
    {
        if (!_checked.Add(hash)) return false;
        Fingerprint ^= Mix(hash);
        return true;
    }
    public void Remove(ulong hash)
    {
        if (_checked.Remove(hash)) Fingerprint ^= Mix(hash);
    }
    public static SearchHistoryContext Create(XiangqiEngine engine, Piece?[,] board, Side turn, IReadOnlyList<Move> history)
    {
        var result = new SearchHistoryContext();
        var scratch = engine.CloneBoard(board);
        var hash = ZobristHash.Compute(scratch, turn);
        if (engine.IsInCheck(scratch, turn)) result.Add(hash);
        for (var i = history.Count - 1; i >= 0; i--)
        {
            var move = history[i];
            if (move.Captured is not null) break;
            hash ^= ZobristHash.PieceKey(move.To.Row, move.To.Col, move.Piece.Side, move.Piece.Type)
                ^ ZobristHash.PieceKey(move.From.Row, move.From.Col, move.Piece.Side, move.Piece.Type)
                ^ ZobristHash.TurnKey(turn) ^ ZobristHash.TurnKey(engine.Opposite(turn));
            scratch[move.To.Row, move.To.Col] = null;
            scratch[move.From.Row, move.From.Col] = move.Piece;
            turn = engine.Opposite(turn);
            if (engine.IsInCheck(scratch, turn)) result.Add(hash);
        }
        return result;
    }
    private static ulong Mix(ulong value)
    {
        value ^= value >> 30; value *= 0xBF58476D1CE4E5B9UL;
        value ^= value >> 27; value *= 0x94D049BB133111EBUL;
        return value ^ (value >> 31);
    }
}
