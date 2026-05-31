"use client";

import { useEffect, useState, useRef } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Separator } from "@/components/ui/separator";
import { Progress } from "@/components/ui/progress";

interface Experiment {
  agent_id: number;
  round_num: number;
  hypothesis: string;
  metric_before: number;
  metric_after: number;
  improved: boolean;
  kept: boolean;
  duration_seconds: number;
  timestamp: number;
  error?: string;
}

interface KnowledgeDoc {
  id: string;
  title: string;
  category: string;
  source: string;
  content: string;
}

interface Data {
  experiments: Experiment[];
  knowledge: KnowledgeDoc[];
  bestKernel: string;
}

function AgentNode({
  id,
  status,
  hypothesis,
  metric,
}: {
  id: number;
  status: "running" | "success" | "failed" | "improved";
  hypothesis: string;
  metric?: number;
}) {
  const colors = {
    running: "border-yellow-500/50 bg-yellow-500/5",
    success: "border-emerald-500/50 bg-primary/5",
    failed: "border-red-500/50 bg-red-500/5",
    improved: "border-blue-500/50 bg-blue-500/5",
  };
  const dots = {
    running: "bg-yellow-500",
    success: "bg-primary",
    failed: "bg-red-500",
    improved: "bg-blue-500",
  };

  return (
    <div className={`border rounded-lg p-3 ${colors[status]} transition-all`}>
      <div className="flex items-center gap-2 mb-1">
        <div className={`w-2 h-2 rounded-full ${dots[status]} ${status === "running" ? "animate-pulse" : ""}`} />
        <span className="text-xs font-mono font-medium">Agent {id}</span>
        {metric !== undefined && metric > 0 && (
          <span className="text-xs text-muted-foreground ml-auto font-mono">
            {metric.toFixed(2)}ms
          </span>
        )}
      </div>
      <p className="text-xs text-muted-foreground leading-relaxed line-clamp-2">
        {hypothesis}
      </p>
    </div>
  );
}

function FileIcon() {
  return (
    <svg width="32" height="32" viewBox="0 0 32 32" fill="none" className="text-primary">
      <path d="M6 4C6 2.89543 6.89543 2 8 2H19L26 9V28C26 29.1046 25.1046 30 24 30H8C6.89543 30 6 29.1046 6 28V4Z" fill="currentColor" fillOpacity="0.15" stroke="currentColor" strokeWidth="1.5"/>
      <path d="M19 2V9H26" stroke="currentColor" strokeWidth="1.5"/>
      <line x1="10" y1="15" x2="22" y2="15" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" opacity="0.5"/>
      <line x1="10" y1="19" x2="22" y2="19" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" opacity="0.5"/>
      <line x1="10" y1="23" x2="17" y2="23" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" opacity="0.5"/>
    </svg>
  );
}

function KnowledgeFile({
  experiment,
  onClick,
}: {
  experiment: Experiment;
  onClick: () => void;
}) {
  const isKept = experiment.kept;
  const isError = !!experiment.error;
  const title = experiment.hypothesis
    ? experiment.hypothesis.slice(0, 40) + (experiment.hypothesis.length > 40 ? "..." : "")
    : isError
    ? "Error Report"
    : "Experiment";

  return (
    <button
      onClick={onClick}
      className={`group flex flex-col items-center gap-2 p-4 rounded-lg border transition-all hover:border-primary/40 hover:bg-primary/5 cursor-pointer text-left ${
        isKept ? "border-primary/30 bg-primary/5" : isError ? "border-red-500/20 bg-red-500/5" : "border-border"
      }`}
    >
      <div className="w-full flex items-center justify-between">
        <div className="flex items-center gap-2 min-w-0">
          <FileIcon />
          <span className="text-xs font-medium truncate">{title}</span>
        </div>
      </div>
      <div className="w-full flex items-center gap-2 mt-1">
        <Badge variant="outline" className="text-[10px] h-4">
          Agent {experiment.agent_id}
        </Badge>
        <Badge variant="outline" className="text-[10px] h-4">
          R{experiment.round_num}
        </Badge>
        {isKept && (
          <Badge className="text-[10px] h-4 bg-primary/10 text-primary border-primary/20">
            committed
          </Badge>
        )}
        {experiment.metric_after > 0 && (
          <span className="text-[10px] text-muted-foreground font-mono ml-auto">
            {experiment.metric_after.toFixed(2)}ms
          </span>
        )}
      </div>
    </button>
  );
}

function KnowledgeDocFile({
  doc,
  onClick,
}: {
  doc: KnowledgeDoc;
  onClick: () => void;
}) {
  const categoryColors: Record<string, string> = {
    fundamentals: "border-blue-500/30 bg-blue-500/5",
    technique: "border-primary/30 bg-primary/5",
    hardware: "border-yellow-500/30 bg-yellow-500/5",
  };

  return (
    <button
      onClick={onClick}
      className={`group flex flex-col gap-2 p-4 rounded-lg border transition-all hover:border-primary/40 hover:bg-primary/5 cursor-pointer text-left ${
        categoryColors[doc.category] || "border-border"
      }`}
    >
      <div className="flex items-center gap-2">
        <FileIcon />
        <span className="text-xs font-medium truncate">{doc.title}</span>
      </div>
      <div className="flex items-center gap-2">
        <Badge variant="outline" className="text-[10px] h-4">{doc.category}</Badge>
        <span className="text-[10px] text-muted-foreground">{doc.source}</span>
      </div>
    </button>
  );
}

function KnowledgeDocViewer({
  doc,
  onClose,
}: {
  doc: KnowledgeDoc;
  onClose: () => void;
}) {
  return (
    <div className="h-full flex flex-col">
      <div className="flex items-center justify-between p-4 border-b border-border">
        <div className="flex items-center gap-2">
          <FileIcon />
          <span className="text-sm font-medium">{doc.title}</span>
          <Badge variant="outline" className="text-[10px]">{doc.category}</Badge>
        </div>
        <button onClick={onClose} className="text-xs text-muted-foreground hover:text-foreground px-2 py-1 rounded hover:bg-muted">
          Close
        </button>
      </div>
      <ScrollArea className="flex-1">
        <div className="p-6">
          <pre className="text-sm font-mono whitespace-pre-wrap leading-relaxed text-muted-foreground">
{`# ${doc.title}
Category: ${doc.category}
Source:   ${doc.source}

${doc.content}`}
          </pre>
        </div>
      </ScrollArea>
    </div>
  );
}

function FileViewer({
  experiment,
  onClose,
}: {
  experiment: Experiment;
  onClose: () => void;
}) {
  const lines = [
    `# Experiment Report`,
    ``,
    `Agent:      ${experiment.agent_id}`,
    `Round:      ${experiment.round_num}`,
    `Status:     ${experiment.kept ? "COMMITTED" : experiment.error ? "ERROR" : experiment.improved ? "IMPROVED" : "NO IMPROVEMENT"}`,
    ``,
    `## Hypothesis`,
    experiment.hypothesis || "N/A",
    ``,
    `## Results`,
    `Metric Before:  ${experiment.metric_before > 0 ? experiment.metric_before.toFixed(4) + "ms" : "N/A"}`,
    `Metric After:   ${experiment.metric_after > 0 ? experiment.metric_after.toFixed(4) + "ms" : "N/A"}`,
    `Duration:       ${experiment.duration_seconds.toFixed(1)}s`,
    ``,
    experiment.error ? `## Error\n${experiment.error}` : "",
    experiment.improved ? `## Analysis\nThis experiment improved the metric by ${Math.abs(experiment.metric_after - experiment.metric_before).toFixed(4)}ms.` : "",
    experiment.kept ? `\nThis result was committed as the new baseline.` : "",
  ].filter(Boolean);

  return (
    <div className="h-full flex flex-col">
      <div className="flex items-center justify-between p-4 border-b border-border">
        <div className="flex items-center gap-2">
          <FileIcon />
          <span className="text-sm font-medium">
            {experiment.hypothesis?.slice(0, 50) || "Experiment Report"}
          </span>
        </div>
        <button onClick={onClose} className="text-xs text-muted-foreground hover:text-foreground px-2 py-1 rounded hover:bg-muted">
          Close
        </button>
      </div>
      <ScrollArea className="flex-1">
        <div className="p-6">
          <pre className="text-sm font-mono whitespace-pre-wrap leading-relaxed text-muted-foreground">
            {lines.join("\n")}
          </pre>
        </div>
      </ScrollArea>
    </div>
  );
}

export default function Home() {
  const [data, setData] = useState<Data>({ experiments: [], knowledge: [], bestKernel: "" });
  const [problem, setProblem] = useState("square-matmul");
  const [isRunning, setIsRunning] = useState(false);
  const [selectedFile, setSelectedFile] = useState<Experiment | null>(null);
  const [selectedDoc, setSelectedDoc] = useState<KnowledgeDoc | null>(null);
  const prevCount = useRef(0);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const res = await fetch("/api/experiments");
        const json = await res.json();
        setData(json);
        if (json.experiments.length > prevCount.current) {
          setIsRunning(true);
          prevCount.current = json.experiments.length;
        }
      } catch {}
    };
    fetchData();
    const interval = setInterval(fetchData, 2000);
    return () => clearInterval(interval);
  }, []);

  const { experiments, knowledge, bestKernel } = data;

  const rounds = [...new Set(experiments.map((e) => e.round_num))].sort((a, b) => a - b);
  const latestRound = rounds.length ? Math.max(...rounds) : 0;
  const latestAgents = experiments.filter((e) => e.round_num === latestRound);

  const validMetrics = experiments.filter((e) => e.metric_after > 0 && !e.error);
  const bestMetric = validMetrics.length ? Math.min(...validMetrics.map((e) => e.metric_after)) : null;
  const totalKept = experiments.filter((e) => e.kept).length;

  const agentIds = [...new Set(experiments.map((e) => e.agent_id))];

  return (
    <div className="h-screen flex flex-col">
      {/* Top bar */}
      <div className="border-b border-primary/20 px-6 py-3 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-2 h-2 rounded-full bg-primary animate-pulse" />
          <h1 className="text-sm font-semibold tracking-tight text-primary">autoresearch</h1>
          <Separator orientation="vertical" className="h-4" />
          <span className="text-xs text-muted-foreground">gpu kernel optimization</span>
        </div>
        <div className="flex items-center gap-4 text-xs text-muted-foreground">
          <span>{experiments.length} experiments</span>
          <span>{totalKept} committed</span>
          {bestMetric && (
            <span className="text-primary font-mono">{bestMetric.toFixed(3)}ms best</span>
          )}
        </div>
      </div>

      {/* Main content */}
      <div className="flex-1 flex overflow-hidden">
        {/* Left: Agent orchestration view */}
        <div className="w-[360px] border-r border-border/50 flex flex-col">
          <div className="p-4 border-b">
            <h2 className="text-xs font-medium text-muted-foreground uppercase tracking-wider text-primary/70 mb-3">
              Orchestrator
            </h2>
            <div className="flex gap-2">
              <Input
                value={problem}
                onChange={(e) => setProblem(e.target.value)}
                placeholder="Problem name..."
                className="h-8 text-xs"
              />
              <Button size="sm" className="h-8 text-xs px-3">
                Run
              </Button>
            </div>
          </div>

          <div className="p-4 border-b">
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-xs font-medium text-muted-foreground uppercase tracking-wider text-primary/70">
                Active Agents
              </h2>
              <Badge variant="outline" className="text-[10px]">
                Round {latestRound}
              </Badge>
            </div>
            <div className="space-y-2">
              {latestAgents.length > 0 ? (
                latestAgents.map((e) => (
                  <AgentNode
                    key={`${e.agent_id}-${e.round_num}`}
                    id={e.agent_id}
                    status={e.error ? "failed" : e.kept ? "success" : e.improved ? "improved" : "running"}
                    hypothesis={e.hypothesis || "Working..."}
                    metric={e.metric_after}
                  />
                ))
              ) : (
                <div className="text-xs text-muted-foreground text-center py-6">
                  No agents active
                </div>
              )}
            </div>
          </div>

          {/* Round history */}
          <ScrollArea className="flex-1 p-4">
            <h2 className="text-xs font-medium text-muted-foreground uppercase tracking-wider text-primary/70 mb-3">
              Round History
            </h2>
            {rounds.map((round) => {
              const roundExps = experiments.filter((e) => e.round_num === round);
              const best = roundExps.filter((e) => e.kept).length;
              const improved = roundExps.filter((e) => e.improved).length;
              const failed = roundExps.filter((e) => e.error).length;

              return (
                <div key={round} className="mb-3 p-2 rounded bg-muted/30">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-mono">Round {round}</span>
                    <div className="flex gap-1">
                      {best > 0 && <Badge className="text-[10px] h-4 bg-primary/10 text-primary border-emerald-500/20">{best} kept</Badge>}
                      {improved > 0 && <Badge className="text-[10px] h-4 bg-blue-500/10 text-blue-500 border-blue-500/20">{improved} up</Badge>}
                      {failed > 0 && <Badge variant="destructive" className="text-[10px] h-4">{failed} err</Badge>}
                    </div>
                  </div>
                  <div className="flex gap-1 mt-1">
                    {roundExps.map((e, i) => (
                      <div
                        key={i}
                        className={`h-1.5 flex-1 rounded-full ${
                          e.kept ? "bg-primary" : e.error ? "bg-red-500" : e.improved ? "bg-blue-500" : "bg-zinc-700"
                        }`}
                      />
                    ))}
                  </div>
                </div>
              );
            })}
          </ScrollArea>
        </div>

        {/* Center + Right: Knowledge base and code */}
        <div className="flex-1 flex flex-col">
          <Tabs defaultValue="knowledge" className="flex-1 flex flex-col">
            <div className="border-b px-4">
              <TabsList className="h-9 bg-transparent">
                <TabsTrigger value="knowledge" className="text-xs">Knowledge Base</TabsTrigger>
                <TabsTrigger value="code" className="text-xs">Best Kernel</TabsTrigger>
                <TabsTrigger value="agents" className="text-xs">Agent History</TabsTrigger>
              </TabsList>
            </div>

            <TabsContent value="knowledge" className="flex-1 m-0 overflow-hidden">
              {selectedDoc ? (
                <KnowledgeDocViewer doc={selectedDoc} onClose={() => setSelectedDoc(null)} />
              ) : selectedFile ? (
                <FileViewer experiment={selectedFile} onClose={() => setSelectedFile(null)} />
              ) : (
                <ScrollArea className="h-full">
                  <div className="p-6">
                    {knowledge.length > 0 && (
                      <>
                        <div className="mb-4">
                          <h2 className="text-sm font-medium">Reference Knowledge</h2>
                          <p className="text-xs text-muted-foreground mt-0.5">
                            {knowledge.length} docs — GPU optimization fundamentals and techniques
                          </p>
                        </div>
                        <div className="grid grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3 mb-8">
                          {knowledge.map((doc) => (
                            <KnowledgeDocFile
                              key={doc.id}
                              doc={doc}
                              onClick={() => setSelectedDoc(doc)}
                            />
                          ))}
                        </div>
                      </>
                    )}

                    <div className="mb-4">
                      <h2 className="text-sm font-medium">Experiment Findings</h2>
                      <p className="text-xs text-muted-foreground mt-0.5">
                        {experiments.length} files — what agents learned from running experiments
                      </p>
                    </div>
                    {experiments.length > 0 ? (
                      <div className="grid grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3">
                        {[...experiments].reverse().map((e, i) => (
                          <KnowledgeFile
                            key={i}
                            experiment={e}
                            onClick={() => setSelectedFile(e)}
                          />
                        ))}
                      </div>
                    ) : (
                      <div className="text-sm text-muted-foreground text-center py-12">
                        No experiment findings yet. Start a research run.
                      </div>
                    )}
                  </div>
                </ScrollArea>
              )}
            </TabsContent>

            <TabsContent value="code" className="flex-1 m-0 overflow-hidden">
              <ScrollArea className="h-full">
                <div className="p-6">
                  <div className="flex items-center justify-between mb-4">
                    <div>
                      <h2 className="text-sm font-medium">Current Best Kernel</h2>
                      {bestMetric && (
                        <p className="text-xs text-muted-foreground mt-0.5">
                          Execution time: <span className="text-primary font-mono">{bestMetric.toFixed(3)}ms</span>
                        </p>
                      )}
                    </div>
                  </div>
                  <div className="rounded-lg border bg-zinc-950 p-4">
                    <pre className="text-xs font-mono text-zinc-300 whitespace-pre-wrap leading-relaxed">
                      {bestKernel || "No kernel loaded"}
                    </pre>
                  </div>
                </div>
              </ScrollArea>
            </TabsContent>

            <TabsContent value="agents" className="flex-1 m-0 overflow-hidden">
              <ScrollArea className="h-full">
                <div className="p-6">
                  <h2 className="text-sm font-medium mb-4">All Agents</h2>
                  <div className="space-y-4">
                    {agentIds.map((id) => {
                      const agentExps = experiments.filter((e) => e.agent_id === id);
                      const bestExp = agentExps.filter((e) => e.metric_after > 0).sort((a, b) => a.metric_after - b.metric_after)[0];

                      return (
                        <div key={id} className="border rounded-lg p-4">
                          <div className="flex items-center justify-between mb-2">
                            <span className="text-sm font-mono font-medium">Agent {id}</span>
                            <div className="flex gap-2">
                              <Badge variant="outline" className="text-[10px]">
                                {agentExps.length} experiments
                              </Badge>
                              {bestExp && (
                                <Badge className="text-[10px] bg-primary/10 text-primary border-emerald-500/20">
                                  best: {bestExp.metric_after.toFixed(3)}ms
                                </Badge>
                              )}
                            </div>
                          </div>
                          {agentExps.map((e, i) => (
                            <div key={i} className="flex items-center gap-2 py-1">
                              <div
                                className={`w-1.5 h-1.5 rounded-full ${
                                  e.kept ? "bg-primary" : e.error ? "bg-red-500" : e.improved ? "bg-blue-500" : "bg-zinc-600"
                                }`}
                              />
                              <span className="text-xs text-muted-foreground truncate flex-1">
                                {e.hypothesis || e.error || "---"}
                              </span>
                              {e.metric_after > 0 && (
                                <span className="text-xs font-mono text-muted-foreground">
                                  {e.metric_after.toFixed(3)}ms
                                </span>
                              )}
                            </div>
                          ))}
                        </div>
                      );
                    })}
                  </div>
                </div>
              </ScrollArea>
            </TabsContent>
          </Tabs>
        </div>
      </div>
    </div>
  );
}
