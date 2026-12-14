# Trace a dense layer

Use an incident with three retries and four timeouts. Explain how the weight rows (1, 1) and (2, -1) transform this input. Trace the first and second outputs separately, including biases -5 and -3 and the effect of ReLU.

Add a second window (6, 1). Give every axis a meaning before computing the batch. Show why storing examples in rows changes the written product. Compare multiplication at matching positions with a row-column product. Reproduce a wrong bias orientation and explain why switching the two examples exposes the problem.

Draw the transformed unit square and interpret its signed area. Reconstruct the original input before ReLU. Then use (2, 5) to show how two different inputs can give the same final answer.

Work each arithmetic step in plain language. Follow the numerical example with a short standard-library Python implementation and an independent NumPy check. Keep the focus on the forward calculation and omit assessments.
