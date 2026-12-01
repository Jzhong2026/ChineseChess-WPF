using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using ChineseChess.Ai;
using ChineseChess.Ai.Neural;
using ChineseChess.Encoding;
using ChineseChess.Evaluation;
using ChineseChess.Models;
using ChineseChess.Search;
using ChineseChess.Services;

namespace ChineseChess.AiMatchRunner;

/// <summary>Line-delimited local protocol for isolated old/new Core processes.
/// Uses only APIs present in the frozen e16dd6e baseline. No external engine.</summary>
internal static class EngineWorkerCommand
{
    public static void Run(string[] args)
    {
        if (args.Length != 2 || args[0] is not ("classic" or "nnue"))
            throw new ArgumentException("--tt-worker <classic|nnue> <model.onnx>");
        var mode = args[0];
        var model = Path.GetFullPath(args[1]);
        var engine = new XiangqiEngine();
        var state = engine.CreateInitialState();
        var applied = new List<int>();
        IAiEngine? ai = null;
        void Reset()
        {
            (ai as IDisposable)?.Dispose();
            ai = mode == "nnue" ? new NeuralValueAlphaBetaAiEngine(model, engine, true) : new XiangqiAiService(engine);
            state = engine.CreateInitialState();
            applied.Clear();
        }
        void Sync(int[] actions)
        {
            if (actions.Length < applied.Count || !applied.SequenceEqual(actions.Take(applied.Count)))
            {
                state = engine.CreateInitialState();
                applied.Clear();
            }
            for (var i = applied.Count; i < actions.Length; i++)
            {
                var action = actions[i];
                var legal = engine.GetLegalMoves(state.Board, state.Turn, state.History);
                var move = legal.SingleOrDefault(m => MoveEncoder.Encode(m) == action)
                    ?? throw new InvalidOperationException("Illegal history action: " + action);
                state = engine.MakeMove(state, move);
                applied.Add(action);
            }
        }
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            Ready = true, Mode = mode, CoreSha256 = Hash(typeof(XiangqiEngine).Assembly.Location),
            NeuralSha256 = Hash(typeof(NeuralValueAlphaBetaAiEngine).Assembly.Location),
            WorkerSha256 = Hash(typeof(EngineWorkerCommand).Assembly.Location),
            ModelSha256 = mode == "nnue" ? Hash(model) : null,
            Runtime = System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription,
        }));
        try
        {
            while (Console.ReadLine() is { } line)
            {
                var request = JsonSerializer.Deserialize<Request>(line) ?? throw new ArgumentException("Empty request");
                if (request.Command == "quit") break;
                if (request.Command == "reset") { Reset(); Console.WriteLine("{\"Reset\":true}"); continue; }
                Sync(request.History ?? Array.Empty<int>());
                if (request.Command == "position")
                {
                    var legal = engine.GetLegalMoves(state.Board, state.Turn, state.History);
                    Console.WriteLine(JsonSerializer.Serialize(new
                    {
                        Side = state.Turn.ToString(), Status = engine.GetGameStatus(state.Board, state.Turn, state.History).ToString(),
                        InCheck = engine.IsInCheck(state.Board, state.Turn), Legal = legal.Select(MoveEncoder.Encode),
                        Key = state.Turn + ":" + string.Join(',', state.Board.Cast<Piece?>().Select(p => p is null ? 0 : 1 + (int)p.Side * 7 + (int)p.Type)),
                    }));
                    continue;
                }
                if (request.Command == "choose")
                {
                    if (ai is null) Reset();
                    // Reset is normally explicit before opening synchronization.
                    Sync(request.History ?? Array.Empty<int>());
                    var allocated = GC.GetAllocatedBytesForCurrentThread();
                    var clock = Stopwatch.StartNew();
                    var result = ai!.ChooseMove(new AiMoveRequest(state.Board, state.Turn, state.History, request.BudgetMs, Difficulty: 4));
                    var elapsed = clock.Elapsed.TotalMilliseconds;
                    var bytes = GC.GetAllocatedBytesForCurrentThread() - allocated;
                    Console.WriteLine(JsonSerializer.Serialize(new
                    {
                        Action = result.Move is null ? (int?)null : MoveEncoder.Encode(result.Move), TimeMs = elapsed, AllocatedBytes = bytes,
                        result.Stats, NeuralEvaluations = ai is NeuralValueAlphaBetaAiEngine nn ? nn.LastEvaluations : 0,
                        NeuralCacheHits = ai is NeuralValueAlphaBetaAiEngine cached ? cached.LastCacheHits : 0,
                    }));
                    continue;
                }
                if (request.Command == "benchmark")
                {
                    using IOnnxSearchEvaluator? value = mode == "nnue" ? new FairyOnnxEvaluator(model) : null;
                    var search = new AlphaBetaSearch(engine, value ?? (IPositionEvaluator)new PositionEvaluator(engine));
                    value?.BeginSearch();
                    var allocated = GC.GetAllocatedBytesForCurrentThread();
                    var clock = Stopwatch.StartNew();
                    var result = search.Search(state.Board, state.Turn, request.Depth, state.History, request.BudgetMs, MoveSelectionOptions.Deterministic);
                    Console.WriteLine(JsonSerializer.Serialize(new
                    {
                        Action = result.Move is null ? (int?)null : MoveEncoder.Encode(result.Move), TimeMs = clock.Elapsed.TotalMilliseconds,
                        AllocatedBytes = GC.GetAllocatedBytesForCurrentThread() - allocated,
                        result.Stats, NeuralEvaluations = value?.Evaluations ?? 0, NeuralCacheHits = value?.CacheHits ?? 0,
                    }));
                    continue;
                }
                throw new ArgumentException("Unknown command: " + request.Command);
            }
        }
        finally { (ai as IDisposable)?.Dispose(); }
    }
    private static string Hash(string path) => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)));
    private sealed record Request(string Command, int[]? History = null, int BudgetMs = 1200, int Depth = 3);
}
