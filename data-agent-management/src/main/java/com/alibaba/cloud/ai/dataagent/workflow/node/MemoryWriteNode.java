/*
 * Copyright 2024-2026 the original author or authors.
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
package com.alibaba.cloud.ai.dataagent.workflow.node;

import com.alibaba.cloud.ai.dataagent.service.memory.MemoryService;
import com.alibaba.cloud.ai.dataagent.util.ChatResponseUtil;
import com.alibaba.cloud.ai.dataagent.util.FluxUtil;
import com.alibaba.cloud.ai.dataagent.util.StateUtil;
import com.alibaba.cloud.ai.graph.GraphResponse;
import com.alibaba.cloud.ai.graph.OverAllState;
import com.alibaba.cloud.ai.graph.action.NodeAction;
import com.alibaba.cloud.ai.graph.streaming.StreamingOutput;
import lombok.AllArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.stereotype.Component;
import reactor.core.publisher.Flux;

import java.util.Map;

import static com.alibaba.cloud.ai.dataagent.constant.Constant.AGENT_ID;
import static com.alibaba.cloud.ai.dataagent.constant.Constant.INPUT_KEY;
import static com.alibaba.cloud.ai.dataagent.constant.Constant.MEMORY_WRITE_NODE_OUTPUT;
import static com.alibaba.cloud.ai.dataagent.constant.Constant.TRACE_THREAD_ID;

/**
 * 记忆写入节点：当意图识别为「记忆写入指令」时，直接把用户明确要求记住的偏好/事实抽取并持久化，
 * 绕过 SQL 分析流水线（因为「记住」不是数据查询，SqlExecutor 只读，无法 INSERT）。
 */
@Slf4j
@Component
@AllArgsConstructor
public class MemoryWriteNode implements NodeAction {

	private final MemoryService memoryService;

	@Override
	public Map<String, Object> apply(OverAllState state) throws Exception {
		String query = StateUtil.getStringValue(state, INPUT_KEY);
		String agentId = StateUtil.getStringValue(state, AGENT_ID);
		String threadId = StateUtil.getStringValue(state, TRACE_THREAD_ID, "");

		log.info("MemoryWriteNode: storing explicit memory for agent {}, thread {}", agentId, threadId);
		// 把确认语作为 AI 回复传给抽取器，构成完整的「用户指令 + AI 确认」对话，便于 LLM 抽取
		String confirmation = "已记住，后续分析会自动参考这条信息。";
		memoryService.extractAndStore(threadId, agentId, query, confirmation);

		Flux<ChatResponse> displayFlux = Flux.just(ChatResponseUtil.createResponse(confirmation));
		Flux<GraphResponse<StreamingOutput>> generator = FluxUtil.createStreamingGeneratorWithMessages(this.getClass(),
				state, result -> Map.of(), displayFlux);

		return Map.of(MEMORY_WRITE_NODE_OUTPUT, generator);
	}

}
