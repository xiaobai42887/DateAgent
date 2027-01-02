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
package com.alibaba.cloud.ai.dataagent.service.mcp;

import com.alibaba.cloud.ai.dataagent.entity.Agent;
import com.alibaba.cloud.ai.dataagent.mapper.AgentMapper;
import com.alibaba.cloud.ai.dataagent.properties.DataAgentProperties;
import com.alibaba.cloud.ai.dataagent.service.graph.GraphService;
import com.fasterxml.jackson.annotation.JsonPropertyDescription;
import lombok.AllArgsConstructor;
import org.springframework.ai.tool.annotation.Tool;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.UUID;
import java.util.concurrent.Callable;

// 封装Mcp 服务
@Service
@AllArgsConstructor
public class McpServerService {

	private final AgentMapper agentMapper;

	private GraphService graphService;

	private final DataAgentProperties dataAgentProperties;

	public record McpToolResponse<T>(boolean success, String code, String message, T data, String traceId) {

		static <T> McpToolResponse<T> success(T data, String traceId) {
			return new McpToolResponse<>(true, "OK", "success", data, traceId);
		}

		static <T> McpToolResponse<T> failure(String code, String message, String traceId) {
			return new McpToolResponse<>(false, code, message, null, traceId);
		}

	}

	public record AgentListRequest(
			@JsonPropertyDescription("按状态过滤，例如 '状态：draft-待发布，published-已发布，offline-已下线") String status,

			@JsonPropertyDescription("按关键词搜索智能体名称或描述") String keyword) {
	}

	@Tool(description = "查询智能体列表，支持按状态和关键词过滤。可以根据智能体的状态（如已发布PUBLISHED、草稿DRAFT等）进行过滤，也可以通过关键词搜索智能体的名称、描述或标签。返回按创建时间降序排列的智能体列表。")
	public McpToolResponse<List<Agent>> listAgentsToolCallback(AgentListRequest agentListRequest) {
		String traceId = UUID.randomUUID().toString();
		try {
			if (agentListRequest == null) {
				return McpToolResponse.failure("MCP-400", "请求参数不能为空", traceId);
			}
			return McpToolResponse.success(
					agentMapper.findByConditions(agentListRequest.status(), agentListRequest.keyword()), traceId);
		}
		catch (Exception e) {
			return McpToolResponse.failure("MCP-500", "智能体查询失败", traceId);
		}
	}

	// NL2SQL 请求参数
	public record Nl2SqlRequest(@JsonPropertyDescription("自然语言查询描述，例如：'查询销售额最高的10个产品'") String naturalQuery,
			@JsonPropertyDescription("智能体ID，用于指定使用哪个智能体进行NL2SQL转换") String agentId) {
	}

	@Tool(description = "将自然语言查询转换为SQL语句。使用指定的智能体将用户的自然语言查询描述转换为可执行的SQL语句，支持复杂的数据查询需求。")
	public McpToolResponse<String> nl2SqlToolCallback(Nl2SqlRequest nl2SqlRequest) {
		String traceId = UUID.randomUUID().toString();
		try {
			if (nl2SqlRequest == null || !org.springframework.util.StringUtils.hasText(nl2SqlRequest.agentId())
					|| !org.springframework.util.StringUtils.hasText(nl2SqlRequest.naturalQuery())) {
				return McpToolResponse.failure("MCP-400", "naturalQuery 和 agentId 不能为空", traceId);
			}
			String sql = executeWithRetry(
					() -> graphService.nl2sql(nl2SqlRequest.naturalQuery(), nl2SqlRequest.agentId()));
			return McpToolResponse.success(sql, traceId);
		}
		catch (Exception e) {
			return McpToolResponse.failure("MCP-502", "NL2SQL 服务暂时不可用", traceId);
		}
	}

	private <T> T executeWithRetry(Callable<T> callable) throws Exception {
		DataAgentProperties.McpAuth config = dataAgentProperties.getMcpAuth();
		int maxAttempts = Math.max(1, config.getMaxRetries() + 1);
		for (int attempt = 1; attempt <= maxAttempts; attempt++) {
			try {
				return callable.call();
			}
			catch (Exception e) {
				if (attempt >= maxAttempts || !isRetryable(e)) {
					throw e;
				}
				try {
					Thread.sleep(config.getRetryBackoffMillis() * (1L << (attempt - 1)));
				}
				catch (InterruptedException interruptedException) {
					Thread.currentThread().interrupt();
					throw interruptedException;
				}
			}
		}
		throw new IllegalStateException("MCP retry exhausted");
	}

	private boolean isRetryable(Exception exception) {
		String message = exception.getMessage();
		if (message == null) {
			return false;
		}
		String lowerCaseMessage = message.toLowerCase();
		return lowerCaseMessage.contains("timeout") || lowerCaseMessage.contains("timed out")
				|| lowerCaseMessage.contains("connection") || lowerCaseMessage.contains("temporarily unavailable")
				|| lowerCaseMessage.contains("503") || lowerCaseMessage.contains("502");
	}

}
