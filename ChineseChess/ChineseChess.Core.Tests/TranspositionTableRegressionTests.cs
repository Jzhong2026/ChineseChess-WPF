using System.Diagnostics;
using ChineseChess.Evaluation;
using ChineseChess.Models;
using ChineseChess.Search;
using ChineseChess.Services;
using Xunit;

namespace ChineseChess.Core.Tests;

public class TranspositionTableRegressionTests
{
    [Fact]
    public void NewRootRetainsValidatedScoresButExplicitClearInvalidatesThem()
    {
        var table = new TranspositionTable(4);
        table.NewSearch();
        table.Store(1, new(4, 999997, TranspositionTable.Exact, null), 1, 77);
        table.NewSearch();
        Assert.True(table.TryProbe(1, 4, -1000000, 1000000, out var entry, out var cutoff, 3, 77));
        Assert.True(cutoff);
        Assert.Equal(999995, entry!.Score);
        Assert.True(table.TryProbe(1, 4, -1000000, 1000000, out _, out cutoff, 3, 78));
        Assert.False(cutoff);
        table.Clear();
        Assert.False(table.TryProbe(1, 4, -1000000, 1000000, out _, out _, 3, 77));
    }

    [Fact]
    public void ARepeatedRootKeepsTheColdScoreAndActuallyReusesScores()
    {
        var engine = new XiangqiEngine();
        var search = new AlphaBetaSearch(engine);
        var board = engine.CreateInitialBoard();
        AiSearchResult Run() => search.Search(board, Side.Red, 3, Array.Empty<Move>(), 10000, MoveSelectionOptions.Deterministic);
        var cold = Run();
        var warm = Run();
        Assert.Equal(3, cold.Stats.DepthReached);
        Assert.Equal(3, warm.Stats.DepthReached);
        Assert.Equal(cold.Stats.BestScore, warm.Stats.BestScore, 6);
        Assert.True(warm.Stats.TtScoreHits > 0);
        Assert.True(warm.Stats.Nodes < cold.Stats.Nodes);
    }
    [Fact]
    public void CollisionsCheckFullHashAndReplaceOnlyShallowEntries()
    {
        var table = new TranspositionTable(4);
        for (ulong hash = 0; hash < 4; hash++) table.Store(hash, new((int)hash + 1, hash, TranspositionTable.Exact, null));
        table.Store(10, new(2, 10, TranspositionTable.Exact, null));
        Assert.Equal(4, table.Count);
        Assert.False(table.TryProbe(0, 1, -100, 100, out _, out _));
        Assert.True(table.TryProbe(3, 4, -100, 100, out var deep, out _));
        Assert.Equal(3, deep!.Score);
        Assert.False(table.TryProbe(100, 1, -100, 100, out _, out _));
        table.Clear();
        Assert.Equal(0, table.Count);
        Assert.False(table.TryProbe(3, 1, -100, 100, out _, out _));
        table.Store(0, new(1, 7, TranspositionTable.Exact, null));
        Assert.True(table.TryProbe(0, 1, -100, 100, out _, out var cutoff));
        Assert.True(cutoff);
    }

    [Fact]
    public void DifferentHistoryCanOrderMovesButCannotCutOffAScore()
    {
        var table = new TranspositionTable();
        var move = new Move(new(9, 0), new(8, 0), new Piece("r", Side.Red, PieceType.Rook));
        table.Store(1, new(5, 500, TranspositionTable.Exact, move), historyContext: 123);
        Assert.True(table.TryProbe(1, 3, -100, 100, out var hint, out var cutoff, historyContext: 456));
        Assert.False(cutoff);
        Assert.Equal(move, hint!.BestMove);
        table.Store(1, new(3, 42, TranspositionTable.Exact, move), historyContext: 456);
        Assert.True(table.TryProbe(1, 3, -100, 100, out var match, out cutoff, historyContext: 456));
        Assert.True(cutoff);
        Assert.Equal(42, match!.Score);
    }

    [Fact]
    public void QuietReversibleHistoryDoesNotUnnecessarilyFragmentTheCache()
    {
        var engine = new XiangqiEngine();
        var state = engine.CreateInitialState();
        void Move(int fr, int fc, int tr, int tc) => state = engine.MakeMove(state,
            new(new(fr, fc), new(tr, tc), state.Board[fr, fc]!));
        Move(9, 1, 7, 2); Move(0, 1, 2, 2); Move(7, 2, 9, 1); Move(2, 2, 0, 1);
        var context = SearchHistoryContext.Create(engine, state.Board, state.Turn, state.History);
        Assert.True(context.IsEmpty);
        Assert.Equal(0UL, context.Fingerprint);
    }

    [Fact]
    public void CaptureDiscardsUnreachableCheckedHistory()
    {
        var engine = new XiangqiEngine();
        var board = engine.EmptyBoard();
        board[0, 4] = new Piece("bg", Side.Black, PieceType.General);
        board[9, 3] = new Piece("rg", Side.Red, PieceType.General);
        board[5, 0] = new Piece("rr", Side.Red, PieceType.Rook);
        board[3, 8] = new Piece("bp", Side.Black, PieceType.Soldier);
        var state = new GameState(board, Side.Red, GameStatus.Playing, Array.Empty<Move>());
        void Move(int fr, int fc, int tr, int tc) => state = engine.MakeMove(state,
            new(new(fr, fc), new(tr, tc), state.Board[fr, fc]!));
        Move(5, 0, 0, 0); Move(0, 4, 1, 4); Move(0, 0, 1, 0); Move(1, 4, 0, 4);
        Assert.False(SearchHistoryContext.Create(engine, state.Board, state.Turn, state.History).IsEmpty);
        Move(1, 0, 1, 8); Move(3, 8, 4, 8); Move(1, 8, 4, 8);
        Assert.NotNull(state.History[^1].Captured);
        Assert.True(SearchHistoryContext.Create(engine, state.Board, state.Turn, state.History).IsEmpty);
    }

    [Fact]
    public void UpdatingAFullTableDoesNotDiscardUnrelatedEntries()
    {
        var table = new TranspositionTable(2);
        table.Store(10, new(3, 10, TranspositionTable.Exact, null));
        table.Store(20, new(3, 20, TranspositionTable.Exact, null));
        table.Store(10, new(4, 11, TranspositionTable.Exact, null));
        Assert.True(table.TryProbe(20, 3, -100, 100, out var entry, out var cutoff));
        Assert.True(cutoff);
        Assert.Equal(20, entry!.Score);
    }

    [Fact]
    public void EqualDepthBoundCannotReplaceAnExactScore()
    {
        var table = new TranspositionTable();
        table.Store(10, new(4, 42, TranspositionTable.Exact, null));
        table.Store(10, new(4, 42, TranspositionTable.Lower, null));
        Assert.True(table.TryProbe(10, 4, -100, 100, out var entry, out var cutoff));
        Assert.True(cutoff);
        Assert.Equal(TranspositionTable.Exact, entry!.Flag);
    }

    [Theory]
    [InlineData(TranspositionTable.Lower, 20, 10)]
    [InlineData(TranspositionTable.Upper, 10, 20)]
    public void EqualDepthWeakerBoundDoesNotEraseStrongerBound(byte flag, double strong, double weak)
    {
        var table = new TranspositionTable();
        table.Store(10, new(4, strong, flag, null));
        table.Store(10, new(4, weak, flag, null));
        table.TryProbe(10, 4, -100, 100, out var entry, out _);
        Assert.Equal(strong, entry!.Score);
    }

    [Fact]
    public void OrdinaryProbesDoNotAllocateRecordCopies()
    {
        var table = new TranspositionTable();
        table.Store(10, new(4, 42, TranspositionTable.Exact, null));
        for (var i = 0; i < 100; i++) table.TryProbe(10, 4, -100, 100, out _, out _);
        var before = GC.GetAllocatedBytesForCurrentThread();
        for (var i = 0; i < 5000; i++) table.TryProbe(10, 4, -100, 100, out _, out _);
        Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 512);
    }

    [Fact]
    public void CachedScoreCannotBypassHistoryDependentCheckBan()
    {
        var engine = new XiangqiEngine();
        var board = engine.EmptyBoard();
        board[0, 4] = new Piece("bg", Side.Black, PieceType.General);
        board[9, 3] = new Piece("rg", Side.Red, PieceType.General);
        board[5, 0] = new Piece("rr", Side.Red, PieceType.Rook);
        // Keep Black a quiet legal move so a different rook move cannot win by
        // incidental stalemate and mask the history-sensitive evaluation.
        board[3, 8] = new Piece("bp", Side.Black, PieceType.Soldier);
        var state = new GameState(board, Side.Red, GameStatus.Playing, Array.Empty<Move>());
        void Move(int fr, int fc, int tr, int tc) => state = engine.MakeMove(state,
            new(new(fr, fc), new(tr, tc), state.Board[fr, fc]!));
        Move(5, 0, 0, 0); Move(0, 4, 1, 4); Move(0, 0, 1, 0); Move(1, 4, 0, 4);
        Assert.Contains(engine.GetLegalMoves(state.Board, Side.Red), m => m.From == new Position(1, 0) && m.To == new Position(0, 0));
        Assert.DoesNotContain(engine.GetLegalMoves(state.Board, Side.Red, state.History), m => m.From == new Position(1, 0) && m.To == new Position(0, 0));
        AlphaBetaSearch Create() => new(engine, new RewardForbiddenCheck());
        double Score(AlphaBetaSearch search, IReadOnlyList<Move> history) => search.Negamax(state.Board, Side.Red, 1,
            double.NegativeInfinity, double.PositiveInfinity, Side.Red, Side.Red, history,
            new SearchState(Stopwatch.StartNew(), 10000), 0);
        var warm = Create();
        var unrestricted = Score(warm, Array.Empty<Move>());
        var freshRestricted = Score(Create(), state.History);
        Assert.NotEqual(unrestricted, freshRestricted);
        Assert.Equal(freshRestricted, Score(warm, state.History));
    }

    private sealed class RewardForbiddenCheck : IPositionEvaluator
    {
        public double Evaluate(Piece?[,] board, Side perspective, Side aiSide)
        {
            var score = board[0, 0] is { Type: PieceType.Rook, Side: Side.Red } ? 10000 : 0;
            return perspective == Side.Red ? score : -score;
        }
    }
}
