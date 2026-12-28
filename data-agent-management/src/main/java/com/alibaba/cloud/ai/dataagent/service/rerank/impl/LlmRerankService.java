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
package com.alibaba.cloud.ai.dataagent.service.rerank.impl;

import com.alibaba.cloud.ai.dataagent.properties.DataAgentProperties;
import com.alibaba.cloud.ai.dataagent.service.aimodelconfig.AiModelRegistry;
import com.alibaba.cloud.ai.dataagent.service.rerank.RerankService;
import com.alibaba.cloud.ai.dataagent.util.JsonUtil;
import com.fasterxml.jackson.core.type.TypeReference;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.document.Document;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/**
 * 复用激活 CHAT 模型做 listwise 重排：把候选编号后交给模型，模型返回按相关度排好的编号数组。
 */
@Slf4j
@Service
@RequiredArgsConstructor
public class LlmRerankService implements RerankService {

	// 每个候选截断的字符数，控制 prompt 体积
	private static final int SNIPPET_CHARS = 500;

	private static final String SYSTEM_PROMPT = """
			你是一个检索结果重排助手。给定一个用户查询和若干候选文档片段（每段前有序号），
			请按候选与查询的相关度从高到低排序。
			只返回一个 JSON 整数数组，元素是候选序号，按相关度从高到低排列，每个序号恰好出现一次。
			不要输出任何解释、Markdown 代码块或多余文字。
			例如：[3,0,7,1,2,4,5,6]
			""";

	private final AiModelRegistry aiModelRegistry;

	private final DataAgentProperties properties;

	@Override
	public List<Document> rerank(String query, List<Document> candidates) {
		DataAgentProperties.RerankProperties config = properties.getRerank();
		if (!config.isEnabled() || candidates == null || candidates.size() <= 1) {
			return candidates;
		}

		List<Document> limited = candidates.size() > config.getMaxCandidates()
				? new ArrayList<>(candidates.subList(0, config.getMaxCandidates())) : candidates;

		try {
			String userMessage = buildUserMessage(query, limited);
			// 走流式：全局默认选项带 streamUsage(true)，非流式 .call() 会把 stream_options
			// 带进请求，deepseek 对非流式请求携带该字段直接 400 → 响应解析失败。
			List<String> chunks = aiModelRegistry.getChatClient()
				.prompt()
				.system(SYSTEM_PROMPT)
				.user(userMessage)
				.stream()
				.content()
				.collectList()
				.block();
			String content = chunks == null ? null : String.join("", chunks);
			List<Integer> order = parseOrder(content, limited.size());
			if (order == null) {
				log.warn("Rerank returned unparseable output, keeping original order");
				return candidates;
			}
			List<Document> reranked = new ArrayList<>(order.size());
			for (Integer idx : order) {
				reranked.add(limited.get(idx));
			}
			log.info("Rerank applied by LLM: {} candidates reordered, order={}", reranked.size(), order);
			return reranked;
		}
		catch (Exception e) {
			// fail-open：重排失败绝不阻断检索，原样返回
			log.warn("Rerank failed, falling back to original order: {}", e.getMessage());
			return candidates;
		}
	}

	private String buildUserMessage(String query, List<Document> candidates) {
		StringBuilder sb = new StringBuilder();
		sb.append("查询：").append(query).append("\n\n候选文档：\n");
		for (int i = 0; i < candidates.size(); i++) {
			String text = candidates.get(i).getText();
			if (text == null) {
				text = "";
			}
			if (text.length() > SNIPPET_CHARS) {
				text = text.substring(0, SNIPPET_CHARS);
			}
			// 换行会让编号和正文串行，压成空格
			sb.append("[").append(i).append("] ").append(text.replace("\n", " ")).append("\n");
		}
		return sb.toString();
	}

	/**
	 * 解析模型返回的 JSON 数组，返回一个合法且完整的排列（每个序号恰好一次）；
	 * 解析不出来返回 null，交给上层 fail-open。
	 */
	private List<Integer> parseOrder(String content, int size) {
		if (content == null) {
			return null;
		}
		int start = content.indexOf('[');
		int end = content.lastIndexOf(']');
		if (start < 0 || end <= start) {
			return null;
		}

		List<Integer> raw;
		try {
			raw = JsonUtil.getObjectMapper()
				.readValue(content.substring(start, end + 1), new TypeReference<List<Integer>>() {
				});
		}
		catch (Exception e) {
			log.warn("Failed to parse rerank output as integer array: {}", content);
			return null;
		}

		Set<Integer> seen = new LinkedHashSet<>();
		for (Integer idx : raw) {
			if (idx != null && idx >= 0 && idx < size) {
				seen.add(idx);
			}
		}
		// 补上模型漏掉的序号（保持原序），保证输出条数 == 输入条数
		for (int i = 0; i < size; i++) {
			seen.add(i);
		}
		return new ArrayList<>(seen);
	}

}
