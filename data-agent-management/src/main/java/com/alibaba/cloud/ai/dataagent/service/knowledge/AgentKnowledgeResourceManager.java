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
package com.alibaba.cloud.ai.dataagent.service.knowledge;

import com.alibaba.cloud.ai.dataagent.constant.Constant;
import com.alibaba.cloud.ai.dataagent.constant.DocumentMetadataConstant;
import com.alibaba.cloud.ai.dataagent.enums.KnowledgeType;
import com.alibaba.cloud.ai.dataagent.enums.SplitterType;
import com.alibaba.cloud.ai.dataagent.util.DocumentConverterUtil;
import com.alibaba.cloud.ai.dataagent.entity.AgentKnowledge;
import com.alibaba.cloud.ai.dataagent.mapper.AgentKnowledgeChunkMapper;
import com.alibaba.cloud.ai.dataagent.service.file.FileStorageService;
import com.alibaba.cloud.ai.dataagent.service.vectorstore.AgentVectorStoreService;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.document.Document;
import org.springframework.ai.reader.tika.TikaDocumentReader;
import org.springframework.core.io.Resource;
import org.springframework.stereotype.Component;
import org.springframework.util.StringUtils;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

// 智能体知识的向量资源和文件资源管理
@Slf4j
@Component
public class AgentKnowledgeResourceManager {

	private final TextSplitterFactory textSplitterFactory;

	private final FileStorageService fileStorageService;

	private final AgentVectorStoreService agentVectorStoreService;

	private final ParentChildChunkingService parentChildChunkingService;

	private final AgentKnowledgeChunkMapper agentKnowledgeChunkMapper;

	public AgentKnowledgeResourceManager(TextSplitterFactory textSplitterFactory, FileStorageService fileStorageService,
			AgentVectorStoreService agentVectorStoreService, ParentChildChunkingService parentChildChunkingService,
			AgentKnowledgeChunkMapper agentKnowledgeChunkMapper) {
		this.textSplitterFactory = textSplitterFactory;
		this.fileStorageService = fileStorageService;
		this.agentVectorStoreService = agentVectorStoreService;
		this.parentChildChunkingService = parentChildChunkingService;
		this.agentKnowledgeChunkMapper = agentKnowledgeChunkMapper;
	}

	public void doEmbedingToVectorStore(AgentKnowledge agentKnowledge) throws Exception {
		// 删旧插新：父块表也要清，parentChunkId 带唯一键，残留的旧行会让重新向量化直接撞键
		this.deleteKnowledgeResources(agentKnowledge.getAgentId(), agentKnowledge.getId());

		if (KnowledgeType.QA.equals(agentKnowledge.getType()) || KnowledgeType.FAQ.equals(agentKnowledge.getType())) {
			processQaKnowledge(agentKnowledge);
		}
		else if (KnowledgeType.DOCUMENT.equals(agentKnowledge.getType())) {
			processDocumentKnowledge(agentKnowledge);
		}
		else {
			throw new RuntimeException("Unsupported KnowledgeType: " + agentKnowledge.getType());
		}
	}

	private void processQaKnowledge(AgentKnowledge knowledge) {
		Document document = DocumentConverterUtil.convertQaFaqKnowledgeToDocument(knowledge);
		agentVectorStoreService.addDocuments(knowledge.getAgentId().toString(), List.of(document));
		log.info("Successfully vectorized AgentKnowledge: id={}, type={}", knowledge.getId(), knowledge.getType());
	}

	private void processDocumentKnowledge(AgentKnowledge knowledge) {

		// 读文件与切割分开：父子分块要自己决定"哪些进向量库、哪些进 MySQL"，
		// 没法走 getSplitter(...).apply(...) 这条"平铺返回"的路
		List<Document> rawDocuments = readDocument(knowledge.getFilePath());
		log.info("Using splitter type: {} for document splitting", knowledge.getSplitterType());

		List<Document> documents;
		if (SplitterType.PARENT_CHILD.getValue().equals(knowledge.getSplitterType())) {
			// 父块已在此方法内写入 agent_knowledge_chunk，返回的只有子块
			documents = parentChildChunkingService.ingest(knowledge, rawDocuments);
		}
		else {
			documents = textSplitterFactory.getSplitter(knowledge.getSplitterType()).apply(rawDocuments);
		}

		if (documents == null || documents.isEmpty()) {
			log.error("No documents extracted from file: knowledgeId={}, filePath={}", knowledge.getId(),
					knowledge.getFilePath());
			throw new RuntimeException("No documents extracted from file");
		}

		// 使用工具类为文档添加元数据
		List<Document> documentsWithMetadata = DocumentConverterUtil
			.convertAgentKnowledgeDocumentsWithMetadata(documents, knowledge);

		// 添加到向量存储
		agentVectorStoreService.addDocuments(knowledge.getAgentId().toString(), documentsWithMetadata);
		log.info("Successfully vectorized DOCUMENT knowledge: id={}, filePath={}, documentCount={}, splitterType={}",
				knowledge.getId(), knowledge.getFilePath(), documentsWithMetadata.size(), knowledge.getSplitterType());

	}

	private List<Document> readDocument(String filePath) {
		// 使用FileStorageService获取文件资源对象
		Resource resource = fileStorageService.getFileResource(filePath);

		// 使用TikaDocumentReader读取文件
		TikaDocumentReader tikaDocumentReader = new TikaDocumentReader(resource);
		return tikaDocumentReader.read();
	}

	/**
	 * 删除一条知识关联的全部外部资源：向量库里的向量 + agent_knowledge_chunk 里的父块。
	 *
	 * <p>
	 * 两个删除各自独立执行、各自 try/catch，最后把结果相与。父块删除不能复用
	 * {@link #deleteFromVectorStore} 里"异常消息含 not found 就算成功"的启发式——那是给
	 * 向量库写的幂等判断，套到父块表上会把"表不存在"这类真失败吞成成功，调用方据此把
	 * is_resource_cleaned 置 1，父块就永久残留且不再重试。
	 * @return 两者都成功才返回 true
	 */
	public boolean deleteKnowledgeResources(Integer agentId, Integer knowledgeId) {
		boolean vectorDeleted = deleteFromVectorStore(agentId, knowledgeId);
		boolean chunkDeleted = deleteParentChunks(knowledgeId);
		return vectorDeleted && chunkDeleted;
	}

	/**
	 * 物理删除父块。影响 0 行也视为成功：非 parent_child 策略的知识本来就没有父块，属于幂等情况。
	 */
	private boolean deleteParentChunks(Integer knowledgeId) {
		try {
			int affected = agentKnowledgeChunkMapper.deleteByAgentKnowledgeId(knowledgeId);
			log.info("Successfully deleted parent chunks, knowledgeId: {}, affectedRows: {}", knowledgeId, affected);
			return true;
		}
		catch (Exception e) {
			log.error("Failed to delete parent chunks, knowledgeId: {}", knowledgeId, e);
			return false;
		}
	}

	/**
	 * 从向量存储中删除知识
	 * @param agentId 代理ID
	 * @param knowledgeId 知识ID
	 * @return 是否删除成功（如果资源不存在也视为成功，实现等幂操作）
	 */
	public boolean deleteFromVectorStore(Integer agentId, Integer knowledgeId) {
		try {

			Map<String, Object> metadata = new HashMap<>();
			metadata.put(Constant.AGENT_ID, agentId.toString());
			metadata.put(DocumentMetadataConstant.DB_AGENT_KNOWLEDGE_ID, knowledgeId);

			agentVectorStoreService.deleteDocumentsByMetedata(agentId.toString(), metadata);
			log.info("Successfully deleted knowledge from vector store, knowledgeId: {}", knowledgeId);
			return true;

		}
		catch (Exception e) {
			// 检查是否是资源不存在的错误，如果是则视为删除成功（等幂操作）
			if (e.getMessage() != null && (e.getMessage().contains("not found")
					|| e.getMessage().contains("does not exist") || e.getMessage().contains("already deleted"))) {
				log.info("Vector data already deleted or not found for knowledgeId: {}, treating as success",
						knowledgeId);
				return true;
			}
			else {
				log.error("Failed to delete knowledge from vector store, knowledgeId: {}", knowledgeId, e);
				return false;
			}
		}
	}

	/**
	 * 删除知识文件
	 * @param knowledge 知识对象
	 * @return 是否删除成功（如果不是文档类型或文件不存在也视为成功）
	 */
	public boolean deleteKnowledgeFile(AgentKnowledge knowledge) {
		// 只有文档类型且有文件路径的知识才需要删除文件
		if (!KnowledgeType.DOCUMENT.equals(knowledge.getType()) || !StringUtils.hasText(knowledge.getFilePath())) {
			log.info("Not a document type or no file path, knowledgeId: {}, treating as success", knowledge.getId());
			return true;
		}

		try {
			boolean fileDeleted = fileStorageService.deleteFile(knowledge.getFilePath());
			if (fileDeleted) {
				log.info("Successfully deleted knowledge file, filePath: {}", knowledge.getFilePath());
				return true;
			}
			else {
				log.error("Failed to delete knowledge file, filePath: {}", knowledge.getFilePath());
				return false;
			}

		}
		catch (Exception e) {
			// 检查是否是文件不存在的错误，如果是则视为删除成功（等幂操作）
			if (e.getMessage() != null
					&& (e.getMessage().contains("not found") || e.getMessage().contains("does not exist")
							|| e.getMessage().contains("already deleted") || e.getMessage().contains("No such file"))) {
				log.info("File already deleted or not found, filePath: {}, treating as success",
						knowledge.getFilePath());
				return true;
			}
			else {
				log.error("Exception when deleting knowledge file, filePath: {}", knowledge.getFilePath(), e);
				return false;
			}
		}
	}

}
