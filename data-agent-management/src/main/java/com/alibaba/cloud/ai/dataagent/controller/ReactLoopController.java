package com.alibaba.cloud.ai.dataagent.controller;

import com.alibaba.cloud.ai.dataagent.dto.GraphRequest;
import com.alibaba.cloud.ai.dataagent.service.graph.ReactLoopServiceImpl;
import com.alibaba.cloud.ai.dataagent.vo.GraphNodeResponse;
import com.alibaba.cloud.ai.graph.exception.GraphStateException;
import lombok.AllArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.http.MediaType;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Sinks;

import java.util.UUID;

@Slf4j
@RestController
@AllArgsConstructor
@RequestMapping("/api")
public class ReactLoopController {
    private final ReactLoopServiceImpl reactLoopService;
    @GetMapping(value = "/stream/react", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<ServerSentEvent<GraphNodeResponse>> streamReact(
            @RequestParam("agentId") String agentId,
            @RequestParam("query") String query,
            @RequestParam(value = "threadId", required = false) String threadId) {

        // 1. 创建 Sink 通道（每个请求一个独立的管道）
        Sinks.Many<ServerSentEvent<GraphNodeResponse>> sink =
                Sinks.many().unicast().onBackpressureBuffer();

        // 2. 构建请求对象
        GraphRequest request = GraphRequest.builder()
                .agentId(agentId)
                .query(query)
                .threadId(threadId != null ? threadId : UUID.randomUUID().toString())
                .build();

        // 3. 交给 Service 驱动图执行（Service 内部异步往 sink 写数据）
        try {
            reactLoopService.graphStreamProcess(sink,request);
        } catch (GraphStateException e) {
            throw new RuntimeException(e);
        }
        return sink.asFlux()
                .doOnCancel(() -> reactLoopService.stopStreamProcessing(request.getThreadId()));
    }
}
