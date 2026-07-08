from agent_ppo.utils import is_iterable

def dfs_iter_apply_fn(x, fn, only_dict=True, input_key=False, belong_key=None, inplace=False, passby=None, only_leaf=True):
    """ 递归地对字典x的叶子结点作用func函数.
    Args:
        x: 待处理字典
        fn: 作用于叶子节点的函数
        only_dict: 只对字典递归
        input_key: 将从属的key值作为输入, 输入到fn中 (从属于list或为根节点时, belong_key=None)
        only_leaf: 仅在叶子节点上作用fn函数
    """
    inputs = [x]
    if input_key: inputs.append(belong_key)
    if passby is not None: inputs.append(passby)
    if (not is_iterable(x)) or (not isinstance(x, dict) and only_dict):
        return fn(*inputs)
    if not only_leaf:
        fn(*inputs)
    if isinstance(x, dict):
        tmp = {}
        for k, v in x.items():
            tmp[k] = dfs_iter_apply_fn(v, fn, only_dict, input_key, k, inplace, passby, only_leaf)
            if inplace:
                x[k] = tmp[k]
    if isinstance(x, list) and not only_dict:
        tmp = []
        for i, elem in enumerate(x):
            tmp.append(dfs_iter_apply_fn(elem, fn, only_dict, input_key, None, inplace, passby, only_leaf))
            if inplace:
                x[i] = tmp[-1]
    return tmp
