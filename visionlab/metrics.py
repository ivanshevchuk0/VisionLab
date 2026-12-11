from time import perf_counter, sleep

start = perf_counter()

sleep(5)

end = perf_counter()

print(end - start)

