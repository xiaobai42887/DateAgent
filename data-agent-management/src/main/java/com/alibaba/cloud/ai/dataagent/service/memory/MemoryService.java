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
package com.alibaba.cloud.ai.dataagent.service.memory;

import org.springframework.ai.document.Document;

import java.util.List;

public interface MemoryService {

	/**
	 * 从一轮对话中抽取长期记忆并持久化（MySQL + 向量库）
	 * @param threadId 会话ID
	 * @param agentId 智能体ID
	 * @param query 用户问题
	 * @param assistantOutput AI 最终回答
	 */
	void extractAndStore(String threadId, String agentId, String query, String assistantOutput);

	/**
	 * 按当前查询语义检索相关记忆
	 * @param agentId 智能体ID
	 * @param query 当前查询
	 * @param topK 返回条数
	 * @return 命中的记忆文档
	 */
	List<Document> retrieve(String agentId, String query, int topK);

	/**
	 * 把检索到的记忆拼成可注入 prompt 的文本
	 * @param memories 检索到的记忆
	 * @return 格式化后的记忆文本
	 */
	String formatForPrompt(List<Document> memories);

	/**
	 * 补偿同步：把 MySQL 中待同步状态的记忆重试写入向量库
	 */
	void retryPendingVectorSync();

}
