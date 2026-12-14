"""Choose sparse Indexer band boundaries from the actual working set."""
from functools import lru_cache

@lru_cache(maxsize=1024)
def band_sizes(rows, capacity, unit=32):
    if rows<=0 or capacity<=0:
        raise ValueError((rows,capacity))
    count=(rows+capacity-1)//capacity
    result=[]
    for remaining in range(count,0,-1):
        low=max(1,rows-(remaining-1)*capacity)
        high=min(capacity,rows-remaining+1)
        goal=(rows+remaining-1)//remaining
        aligned=(goal+unit//2)//unit*unit
        if remaining>1 and low<=aligned<=high:
            n=aligned
        else:
            n=max(low,min(goal,high))
        result.append(n)
        rows-=n
    return tuple(result)

def enlarged_limit(q,width,current,counts,blocks,layer):
    # The existing choose_step enforces its live device-memory and byte budget
    # after this function. The cardinality here is actual scored rows, including
    # the packed case in which a member owns zero local queries.
    n=sum(map(int,counts))
    if current<=0 or n<=current or n>q.shape[0] or width<=0 or width%4:
        return current
    if blocks is not None or tuple(q.shape[1:])!=(32,128):
        return current
    old=(n+current-1)//current
    limit=min(n,current*18//10,(1380<<20)//(4*width))
    if limit<=current:return current
    fewer=(n+limit-1)//limit
    if fewer>=old:return current
    proposed=(n+fewer-1)//fewer
    aligned=(proposed+31)//32*32
    return aligned if aligned<=limit else proposed

