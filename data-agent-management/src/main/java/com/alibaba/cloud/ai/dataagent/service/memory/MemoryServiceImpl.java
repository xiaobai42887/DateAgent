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

import com.alibaba.cloud.ai.dataagent.constant.Constant;
import com.alibaba.cloud.ai.dataagent.constant.DocumentMetadataConstant;
import com.alibaba.cloud.ai.dataagent.dto.prompt.MemoryExtractionDTO;
import com.alibaba.cloud.ai.dataagent.entity.AgentMemory;
import com.alibaba.cloud.ai.dataagent.mapper.AgentMemoryMapper;
import com.alibaba.cloud.ai.dataagent.prompt.PromptHelper;
import com.alibaba.cloud.ai.dataagent.properties.DataAgentProperties;
import com.alibaba.cloud.ai.dataagent.service.llm.LlmService;
import com.alibaba.cloud.ai.dataagent.util.JsonParseUtil;
import com.alibaba.cloud.ai.dataagent.util.MarkdownParserUtil;
import com.fasterxml.jackson.core.type.TypeReference;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.ai.vectorstore.filter.Filter;
import org.springframework.ai.vectorstore.filter.FilterExpressionBuilder;
import org.springframework.stereotype.Service;

import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;



@Slf4j
@Service
public class MemoryServiceImpl implements MemoryService {

	private final LlmService llmService;

	private final VectorStore vectorStore;

	private final AgentMemoryMapper agentMemoryMapper;

	private final DataAgentProperties dataAgentProperties;

	private static final int MAX_EXISTING_MEMORIES_FOR_DEDUP = 20;

	private static final double RETRIEVE_THRESHOLD = 0.4;

	private static final double DEDUP_THRESHOLD = 0.85;

	private static final int SYNC_STATUS_PENDING = 0;

	private static final int SYNC_STATUS_SYNCED = 1;

	private static final int SYNC_STATUS_FAILED = 2;

	private static final int MAX_VECTOR_SYNC_RETRY = 3;

	private static final int VECTOR_SYNC_BATCH_SIZE = 20;

	private static final String MEMORY_ID_METADATA = "memoryId";

	private final JsonParseUtil jsonParseUtil;

	public MemoryServiceImpl(LlmService llmService, VectorStore vectorStore, AgentMemoryMapper agentMemoryMapper,
			DataAgentProperties dataAgentProperties, JsonParseUtil jsonParseUtil) {
		this.llmService = llmService;
		this.vectorStore = vectorStore;
		this.agentMemoryMapper = agentMemoryMapper;
		this.dataAgentProperties = dataAgentProperties;
		this.jsonParseUtil = jsonParseUtil;
	}

	@Override
	//（抽取记忆的过程）
	public void extractAndStore(String threadId, String agentId, String query, String assistantOutput) {
		log.info("Start memory extraction, thread={}, agent={}, answerLength={}", threadId, agentId,
				assistantOutput == null ? 0 : assistantOutput.length());
		// TODO 手撕 ③：查已有记忆 → 生成 prompt → 调 LLM → convert 解析 → 去重 → 存 MySQL + 向量库
		try {
			//1.读已有记忆，拼成去重上下文给llm防止抽取重复
			List<AgentMemory> existingMemories = agentMemoryMapper
					.selectRecentByAgentId(Integer.valueOf(agentId), MAX_EXISTING_MEMORIES_FOR_DEDUP);
			log.info("Loaded {} existing memories for dedup", existingMemories.size());
			String existingContext = existingMemories.stream()
					.map(AgentMemory::getMemoryText)
			        .collect(Collectors.joining("\n"));
			//2.拼本轮的对话 定一个接收到的格式
			String conversation = "用户: " + query + "\nAI: " + assistantOutput;

			//3.生成抽取的prompt(按照模板填充好的prompt)
			String prompt = PromptHelper.buildMemoryExtractionPrompt(conversation,existingContext);

			//4.把填好的模版内容发给llm，给他定义这个角色，返回一个流式响应，通过阻塞拿到json字符串
			String llmOutput = llmService.blockToString(llmService.callUser(prompt));
			String outputPreview = llmOutput == null ? "(null)"
					: (llmOutput.length() > 500 ? llmOutput.substring(0, 500) + "..." : llmOutput);
			log.info("LLM extraction raw output ({} chars): {}", llmOutput == null ? 0 : llmOutput.length(),
					outputPreview);

			//5.把这个 JSON 字符串「翻译」成 Java 对象列表（extracted），后面才能取字段。
			if (llmOutput == null || llmOutput.isBlank()) {
				log.info("LLM returned empty output for thread {}, skip store", threadId);
				return;
			}
			// 先剥离 markdown 代码块，再交给 JsonParseUtil 解析（兼容 </think> 标签 + 自动修复）
			String content = MarkdownParserUtil.extractText(llmOutput.trim());
			List<MemoryExtractionDTO> extracted = jsonParseUtil.tryConvertToObject(content,
					new TypeReference<List<MemoryExtractionDTO>>() {
					});
			log.info("Parsed {} memories: {}", extracted == null ? 0 : extracted.size(), extracted);
			if (extracted == null || extracted.isEmpty()) {
				log.info("No memory extracted for thread {}, skip store", threadId);
				return;
			}

			//6.去重+存储
			for (MemoryExtractionDTO dto : extracted) {
				//如果检测到是重复记忆，就跳过本次循环，不执行数据库插入，不保存这条记忆
				if (isDuplicate(dto.getFact(),agentId)){
					log.debug("Skip duplicate memory: {}", dto.getFact());
					continue;
				}
				storeMemory(threadId, agentId, dto);
			}

		} catch (Exception e) {
			// 降级：记忆抽取失败绝不能阻塞主分析流程
			log.warn("Memory extraction failed for thread {}, agent {}", threadId, agentId, e);
		}
	}

	//去重：以新记忆为 query 检索，命中高相似（>=0.85）即视为已存在
	private boolean isDuplicate(String newMemoryText, String agentId) {
		SearchRequest request =  SearchRequest.builder()// 1. 创建一个「构造器」
				.query(newMemoryText) // 2. 设置查询文本
				.topK(1)              // 3. 设置最多返回条数
				.similarityThreshold(DEDUP_THRESHOLD) // 4. 设置相似度门槛
				.filterExpression(buildMemoryFilter(agentId)) // 5. 设置元数据过滤
				.build();             // 6. 产出最终对象

		// 检索不到任何 >= 0.85 的旧记忆 → 不重复 → 返回 false
		boolean duplicate = !vectorStore.similaritySearch(request).isEmpty();
		log.info("Dedup for '{}': duplicate={}", newMemoryText, duplicate);
		return duplicate;
	}

	// 构造「agentId == x && vectorType == memory」的过滤条件，保证只在本 agent 的记忆里查
	private Filter.Expression buildMemoryFilter(String agentId) {
		FilterExpressionBuilder b = new FilterExpressionBuilder();
		Filter.Expression agentEq = b.eq(Constant.AGENT_ID, agentId).build();
		Filter.Expression typeEq = b.eq(DocumentMetadataConstant.VECTOR_TYPE, DocumentMetadataConstant.MEMORY).build();
		return new Filter.Expression(Filter.ExpressionType.AND, agentEq, typeEq);
	}

	// 一条记忆双写：MySQL（事实源）+ 向量库（检索索引，add 会自动向量化）
	private void storeMemory(String threadId, String agentId, MemoryExtractionDTO dto) {
		AgentMemory memory = AgentMemory.builder()
				.agentId(Integer.valueOf(agentId))
				.threadId(threadId)
				.memoryText(dto.getFact())
				.memoryType(dto.getType())
				.importance(dto.getImportance())
				.vectorSyncStatus(SYNC_STATUS_PENDING)
				.vectorSyncRetryCount(0)
				.build();
		agentMemoryMapper.insert(memory);
		log.info("Inserted to MySQL, id={}, type={}, text={}", memory.getId(), dto.getType(), dto.getFact());
		syncMemoryToVector(memory);
	}

	// 同步一条记忆到向量库：文档 ID 由 MySQL 主键生成，重试时覆盖写保证幂等；
	// 失败只更新同步状态并返回，不抛异常阻塞其他记忆和主流程
	private boolean syncMemoryToVector(AgentMemory memory) {
		try {
			Map<String, Object> metadata = new HashMap<>();
			metadata.put(Constant.AGENT_ID, String.valueOf(memory.getAgentId()));
			metadata.put(DocumentMetadataConstant.VECTOR_TYPE, DocumentMetadataConstant.MEMORY);
			metadata.put(MEMORY_ID_METADATA, String.valueOf(memory.getId()));
			Document document = new Document(buildVectorDocumentId(memory.getId()), memory.getMemoryText(), metadata);
			vectorStore.add(List.of(document));
		}
		catch (Exception e) {
			markVectorSyncFailure(memory, e);
			return false;
		}
		int retryCount = memory.getVectorSyncRetryCount() == null ? 0 : memory.getVectorSyncRetryCount();
		try {
			agentMemoryMapper.updateVectorSyncState(memory.getId(), SYNC_STATUS_SYNCED, retryCount);
			log.info("Synced memory to vector store, id={}, agent={}", memory.getId(), memory.getAgentId());
		}
		catch (Exception e) {
			// 向量已写入但状态没更新：记录保持待同步，下次补偿会用同一文档 ID 幂等重写
			log.warn("Vector synced but failed to update sync state, id={}", memory.getId(), e);
		}
		return true;
	}

	private void markVectorSyncFailure(AgentMemory memory, Exception cause) {
		int retryCount = (memory.getVectorSyncRetryCount() == null ? 0 : memory.getVectorSyncRetryCount()) + 1;
		int status = retryCount >= MAX_VECTOR_SYNC_RETRY ? SYNC_STATUS_FAILED : SYNC_STATUS_PENDING;
		try {
			agentMemoryMapper.updateVectorSyncState(memory.getId(), status, retryCount);
		}
		catch (Exception e) {
			log.warn("Failed to update vector sync state, id={}", memory.getId(), e);
		}
		log.warn("Vector sync failed, id={}, retryCount={}, status={}", memory.getId(), retryCount, status, cause);
	}

	private String buildVectorDocumentId(Long memoryId) {
		return "agent_memory_" + memoryId;
	}

	@Override
	public void retryPendingVectorSync() {
		List<AgentMemory> pendingMemories = agentMemoryMapper.selectPendingVectorSync(MAX_VECTOR_SYNC_RETRY,
				VECTOR_SYNC_BATCH_SIZE);
		if (pendingMemories == null || pendingMemories.isEmpty()) {
			return;
		}
		log.info("Retrying vector sync for {} pending memories", pendingMemories.size());
		for (AgentMemory memory : pendingMemories) {
			syncMemoryToVector(memory);
		}
	}
//存进向量库的过滤条件
	@Override
	public List<Document> retrieve(String agentId, String query, int topK) {
		log.info("Retrieving memory for agent {}, query: {}", agentId, query);
		try {
			SearchRequest request = SearchRequest.builder()
				.query(query)
				.topK(topK)
				.similarityThreshold(RETRIEVE_THRESHOLD)
				.filterExpression(buildMemoryFilter(agentId))
				.build();
			List<Document> docs = vectorStore.similaritySearch(request);
			log.info("Retrieved {} memories for agent {}", docs.size(), agentId);
			return docs;
		}
		catch (Exception e) {
			// 降级：检索失败返回空列表，绝不能阻塞主分析流程
			log.warn("Memory retrieve failed for agent {}, query {}", agentId, query, e);
			return Collections.emptyList();
		}
	}

	@Override
	public String formatForPrompt(List<Document> memories) {
		if (memories == null || memories.isEmpty()) {
			return "(无)";
		}
		return memories.stream()
			.map(Document::getText)
			.collect(Collectors.joining("\n"));
	}

}
