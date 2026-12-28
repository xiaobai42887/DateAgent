package com.alibaba.cloud.ai.dataagent.constant;
/**
 * @author xiaobai
 */
public final class ReactloopConstant {
    private ReactloopConstant() {}

   //图名
    public  static final String REACT_LOOP_GRAPH = "reactLoopGraph";

   //节点名字
    public static final String THINK_NODE = "THINK_NODE";
    public static final String ACT_NODE = "ACT_NODE";
    public static final String OBSERVE_NODE = "OBSERVE_NODE";

    // ========== State Key（用于节点间数据传递） ==========
    public static final String THINK_NODE_OUTPUT = "THINK_NODE_OUTPUT";
    public static final String ACT_NODE_OUTPUT = "ACT_NODE_OUTPUT";
    public static final String OBSERVE_NODE_OUTPUT = "OBSERVE_NODE_OUTPUT";
    public static final String LOOP_COUNT = "LOOP_COUNT";
    public static final String HISTORY_LIST = "HISTORY_LIST";

    // ========== 通用 Key ==========
    public static final String REACT_INPUT_KEY = "reactInput";
    public static final String REACT_RESULT = "reactResult";

    // ========== 循环控制 ==========
    public static final int MAX_LOOP = 5;  // 最大循环轮次，防止死循环

}
