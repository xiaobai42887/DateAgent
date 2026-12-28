/*
 * Copyright 2026 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.alibaba.cloud.ai.dataagent.service.graph;

/**
 * @author xiaobai
 */

import com.alibaba.cloud.ai.dataagent.dto.GraphRequest;
import com.alibaba.cloud.ai.dataagent.vo.GraphNodeResponse;
import com.alibaba.cloud.ai.graph.*;
import com.alibaba.cloud.ai.graph.exception.GraphStateException;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.stereotype.Service;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Sinks;

import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;

import static com.alibaba.cloud.ai.dataagent.constant.Constant.*;
import static com.alibaba.cloud.ai.dataagent.constant.ReactloopConstant.LOOP_COUNT;
import static com.alibaba.cloud.ai.dataagent.constant.ReactloopConstant.REACT_INPUT_KEY;

/**
 * 编译图 + 执行 SSE 流式推送。注入的是 reactLoopGraph，
 */
@Service
@Slf4j
public class ReactLoopServiceImpl {
    private final CompiledGraph compiledGraph;//编译后的可执行图
    private final ExecutorService executor;//线程池
    private final ConcurrentHashMap<String, Boolean> activeStreams = new ConcurrentHashMap<>();//活跃流追踪表

    public ReactLoopServiceImpl(
            //指定注入
            @Qualifier("reactStateGraph") StateGraph reactStateGraph,
            ExecutorService executor) throws GraphStateException{

        this.compiledGraph = reactStateGraph.compile(CompileConfig.builder().build());
        this.executor = executor;
    }

//ServerSentEvent<GraphNodeResponse> 表示每条数据都是标准 SSE 事件格式，里面包装了 GraphNodeResponse（哪个节点、输出了什么内容）。
//GraphRequest request 请求体，从前端传过来的参数封装成一个对象
    public void graphStreamProcess(Sinks.Many<ServerSentEvent<GraphNodeResponse>> sink,
                                   GraphRequest graphRequest) throws GraphStateException {
        String threadId = graphRequest.getThreadId();
        String agentId = graphRequest.getAgentId();
        activeStreams.put(threadId, true);

        //给图准备初始state
        Map<String,Object> initialState = Map.of(
                REACT_INPUT_KEY, graphRequest.getQuery(),
                AGENT_ID,graphRequest.getAgentId(),
                LOOP_COUNT,1,
                TRACE_THREAD_ID,threadId
        );

        //异步执行线程
        CompletableFuture.runAsync(() -> {
            // ① 启动图执行：把用户输入喂给编译好的图
            Flux<NodeOutput> nodeOutputFlux = compiledGraph.stream(
                    initialState,
                    RunnableConfig.builder().threadId(threadId).build()//框架把状态持久化到这个threadID下
            );
            // ② 订阅惰性流：设置三个回调,写三个触发时机
            nodeOutputFlux.subscribe(
                    output -> handleNodeOutput(sink , graphRequest , output),//onNext: 每个节点输出 → sink.tryEmitNext(SSE) → 前端实时展示
                    error ->handleError(sink,agentId,threadId,error),//异常 → 通知前端 + 清理
                    () -> handleComplete(sink,agentId,threadId)//图结束 → 通知前端流关闭
            );
        }, executor);
}
//    SSE 协议要求：当服务端出错时，不能直接断开连接什么都不说——前端不知道发生了什么。正确的做法是先发一个 event: error事件，前端收到后可以做友好提示，然后连接自然关闭。
    private void handleError(Sinks.Many<ServerSentEvent<GraphNodeResponse>> sink, String agentId,String threadId, Throwable error) {
        log.error("stearm error,threadId:{}",threadId,error.getMessage());
//        往管道里塞一条消息。
        sink.tryEmitNext(ServerSentEvent.builder(
                        GraphNodeResponse.error(agentId, threadId, error.getMessage()))
                .event(STREAM_EVENT_ERROR)
                .build());
        activeStreams.remove(threadId);
    }

    private void handleComplete(Sinks.Many<ServerSentEvent<GraphNodeResponse>> sink, String agentId,String threadId) {
        log.info("stearm complete,threadId:{}",threadId);
        sink.tryEmitNext(ServerSentEvent.builder(GraphNodeResponse.complete(agentId, threadId))
                .event(STREAM_EVENT_COMPLETE)
                //设置sse数据体
                .build());
        activeStreams.remove(threadId);
    }

    public void stopStreamProcessing(String threadId) {
        activeStreams.remove(threadId);
    }


    private void handleNodeOutput(Sinks.Many<ServerSentEvent<GraphNodeResponse>> sink , GraphRequest graphRequest , NodeOutput output) {
    }


}
