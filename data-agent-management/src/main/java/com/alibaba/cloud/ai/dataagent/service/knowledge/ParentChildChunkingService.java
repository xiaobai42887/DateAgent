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

import com.alibaba.cloud.ai.dataagent.constant.DocumentMetadataConstant;
import com.alibaba.cloud.ai.dataagent.entity.AgentKnowledge;
import com.alibaba.cloud.ai.dataagent.entity.AgentKnowledgeChunk;
import com.alibaba.cloud.ai.dataagent.mapper.AgentKnowledgeChunkMapper;
import com.alibaba.cloud.ai.dataagent.properties.DataAgentProperties;
import com.alibaba.cloud.ai.dataagent.splitter.ParagraphTextSplitter;
import com.alibaba.cloud.ai.dataagent.splitter.SentenceSplitter;
import lombok.AllArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.document.Document;
import org.springframework.stereotype.Component;
import org.springframework.util.Assert;
import org.springframework.util.StringUtils;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * 父子分块（Parent-Child Chunking）。
 *
 * <p>
 * 父块大（默认 1000 字符），存 MySQL 负责被 LLM 阅读；子块小（默认 200 字符），
 * 进向量库负责被检索。子块的 metadata 里写 parentChunkId，检索命中后靠它换回父块。
 *
 * <p>
 * 这里刻意不复用 {@link TextSplitterFactory}：工厂里的 paragraph / sentence 两个 Bean
 * 共用 {@code textSplitter.chunkSize}，拿到的会是 1000 字符的切割器，childChunkSize
 * 会变成死配置。所以直接用 Builder 现造。
 */
@Slf4j
@Component
@AllArgsConstructor
public class ParentChildChunkingService {

	private final AgentKnowledgeChunkMapper agentKnowledgeChunkMapper;

	private final DataAgentProperties dataAgentProperties;

	/**
	 * 切割并入库。
	 *
	 * <p>
	 * 副作用：把父块写入 agent_knowledge_chunk。返回值是**只应该进向量库的子块**，
	 * 父块不会出现在返回值里。
	 * @param knowledge 知识对象，必须有 id 和 agentId
	 * @param rawDocuments 已经读好的原始文档（不再重复读文件）
	 * @return 带 parentChunkId 的子块列表，交给 addDocuments 去 embed
	 */
	public List<Document> ingest(AgentKnowledge knowledge, List<Document> rawDocuments) {
		Assert.notNull(knowledge, "AgentKnowledge cannot be null.");
		Assert.notNull(knowledge.getId(), "AgentKnowledge id cannot be null.");
		Assert.notNull(knowledge.getAgentId(), "AgentKnowledge agentId cannot be null.");

		DataAgentProperties.ParentChild config = dataAgentProperties.getParentChild();
		ParagraphTextSplitter parentSplitter = ParagraphTextSplitter.builder()
			.chunkSize(config.getParentChunkSize())
			.paragraphOverlapChars(config.getParentOverlapChars())
			.build();
		SentenceSplitter childSplitter = SentenceSplitter.builder()
			.withChunkSize(config.getChildChunkSize())
			.withSentenceOverlap(config.getChildSentenceOverlap())
			.build();

		List<AgentKnowledgeChunk> parentChunks = new ArrayList<>();
		List<Document> childDocuments = new ArrayList<>();

		// 保证 parentChunkId 里的序号在整个知识内单调递增且唯一
		int parentIndex = 0;
		for (Document rawDocument : rawDocuments) {
			if (!StringUtils.hasText(rawDocument.getText())) {
				continue;
			}

			// 逐个原始文档独立切父块，避免一个父块横跨两份来源文档
			for (String parentText : parentSplitter.splitText(rawDocument.getText())) {
				String parentChunkId = knowledge.getId() + "_" + parentIndex;
				parentChunks.add(buildParentChunk(knowledge, parentChunkId, parentIndex, parentText));
				childDocuments.addAll(splitChildren(childSplitter, parentText, parentChunkId));
				parentIndex++;
			}
		}

		if (parentChunks.isEmpty()) {
			log.warn("Parent-child chunking produced no chunks, knowledgeId={}", knowledge.getId());
			return List.of();
		}

		// 单条多行 INSERT，MySQL 单语句本身原子，不需要外层事务
		agentKnowledgeChunkMapper.insertBatch(parentChunks);

		assertAllChildrenTagged(childDocuments);

		log.info("Parent-child chunking done: knowledgeId={}, parentChunkCount={}, childChunkCount={}",
				knowledge.getId(), parentChunks.size(), childDocuments.size());
		return childDocuments;
	}

	/**
	 * 对单个父块切子块。
	 *
	 * <p>
	 * 必须逐个父块调用：SentenceSplitter.apply 会把输入扇平成一个列表，
	 * 一次传多个父块就分不清子块归属谁了。
	 */
	private List<Document> splitChildren(SentenceSplitter childSplitter, String parentText, String parentChunkId) {
		List<Document> children = childSplitter.apply(List.of(new Document(parentText)));

		List<Document> tagged = new ArrayList<>(children.size());
		for (Document child : children) {
			tagged.add(withParentChunkId(child, parentChunkId));
		}
		return tagged;
	}

	/**
	 * 把 parentChunkId 写进子块 metadata。
	 *
	 * <p>
	 * 只拷贝 metadata、不拷贝父块正文，否则父块全文会跟着 200 字符的子块一起
	 * 被序列化进 SimpleVectorStore 的本地文件，体积膨胀数倍。
	 */
	private Document withParentChunkId(Document child, String parentChunkId) {
		Map<String, Object> metadata = new HashMap<>(child.getMetadata());
		metadata.put(DocumentMetadataConstant.PARENT_CHUNK_ID, parentChunkId);
		return new Document(child.getId(), child.getText(), metadata);
	}

	private AgentKnowledgeChunk buildParentChunk(AgentKnowledge knowledge, String parentChunkId, int index,
			String parentText) {
		AgentKnowledgeChunk chunk = new AgentKnowledgeChunk();
		chunk.setParentChunkId(parentChunkId);
		chunk.setAgentKnowledgeId(knowledge.getId());
		chunk.setAgentId(knowledge.getAgentId());
		chunk.setChunkIndex(index);
		chunk.setContent(parentText);
		chunk.setCharCount(parentText.length());
		return chunk;
	}

	/**
	 * 拦住"父块混进返回值被 embed"这种情况。addDocuments 只校验 agentId，不会拦父块，
	 * 而父块一旦被 embed 就是静默的向量库膨胀 + 检索结果错乱，所以在这里兜一道。
	 */
	private void assertAllChildrenTagged(List<Document> childDocuments) {
		for (Document child : childDocuments) {
			if (!child.getMetadata().containsKey(DocumentMetadataConstant.PARENT_CHUNK_ID)) {
				throw new IllegalStateException(
						"Child document without parentChunkId would be embedded as a standalone chunk, docId="
								+ child.getId());
			}
		}
	}

	/**
	 * 检索扩父：把命中的子块换成它所属的父块，让 LLM 读到的是完整上下文而不是 200 字符碎片。
	 *
	 * <p>
	 * 两条降级路径缺一不可：没有 parentChunkId 的文档（QA/FAQ 与其他切割策略）原样透传；
	 * 有 parentChunkId 但父块查不到的退回子块本身——宁可上下文短，也不能让证据凭空消失。
	 *
	 * <p>
	 * 幂等：扩父后的文档仍带 parentChunkId，重复调用只会用父块正文再替换一次，结果不变。
	 * @param hits 向量库命中的子块
	 * @return 扩父后的文档，同一父块按首次命中顺序只保留一条
	 */
	public List<Document> expandToParents(List<Document> hits) {
		if (hits == null || hits.isEmpty()) {
			return List.of();
		}

		Map<String, AgentKnowledgeChunk> parentById = loadParents(hits);

		List<Document> expanded = new ArrayList<>(hits.size());
		Set<String> emittedParentIds = new HashSet<>();

		for (Document hit : hits) {
			String parentChunkId = parentChunkIdOf(hit);
			if (parentChunkId == null) {
				expanded.add(hit);
				continue;
			}

			// 同一个父块被多个子块命中时只留首次命中那条，避免把重复上下文塞给 LLM
			if (!emittedParentIds.add(parentChunkId)) {
				continue;
			}

			AgentKnowledgeChunk parent = parentById.get(parentChunkId);
			if (parent == null) {
				log.warn("Parent chunk not found, falling back to the child document. parentChunkId={}", parentChunkId);
				expanded.add(hit);
				continue;
			}

			expanded.add(toParentDocument(hit, parent));
		}

		log.info("Expanded {} child hits into {} documents", hits.size(), expanded.size());
		return expanded;
	}

	/**
	 * 一条 IN 查询捞回所有父块，避免逐个子块查库的 N+1。
	 */
	private Map<String, AgentKnowledgeChunk> loadParents(List<Document> hits) {
		Set<String> parentChunkIds = new LinkedHashSet<>();
		for (Document hit : hits) {
			String parentChunkId = parentChunkIdOf(hit);
			if (parentChunkId != null) {
				parentChunkIds.add(parentChunkId);
			}
		}

		if (parentChunkIds.isEmpty()) {
			return Map.of();
		}

		Map<String, AgentKnowledgeChunk> parentById = new HashMap<>();
		for (AgentKnowledgeChunk parent : agentKnowledgeChunkMapper
			.selectByParentChunkIds(new ArrayList<>(parentChunkIds))) {
			parentById.put(parent.getParentChunkId(), parent);
		}
		return parentById;
	}

	private String parentChunkIdOf(Document document) {
		Object parentChunkId = document.getMetadata().get(DocumentMetadataConstant.PARENT_CHUNK_ID);
		return parentChunkId == null ? null : parentChunkId.toString();
	}

	/**
	 * 用父块正文构造 Document，metadata 沿用子块的整份拷贝。
	 *
	 * <p>
	 * 必须整份拷贝而不是只补 parentChunkId：下游 EvidenceRecallNode 会用 metadata 里的
	 * agentKnowledgeId 做类型判断，字段缺一个就是 NPE，而那个 NPE 会被上层的 catch
	 * 吞成空证据，只表现为"检索质量变差"这种无声故障。拷贝而非原地修改，是因为
	 * Spring AI 某些版本的 getMetadata() 返回不可变视图。
	 */
	private Document toParentDocument(Document child, AgentKnowledgeChunk parent) {
		Map<String, Object> metadata = new HashMap<>(child.getMetadata());
		return new Document(child.getId(), parent.getContent(), metadata);
	}

}
